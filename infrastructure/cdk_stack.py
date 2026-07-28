"""
FoodPulse — AWS CDK Infrastructure
====================================
Deploys the complete cloud architecture:

  Frontend:   CloudFront + S3 (static hosting)
  API:        API Gateway (REST) → Lambda
  Data:       S3 (Data Lake, partitioned), DynamoDB (real-time KPIs)
  Compute:    Lambda (Python 3.12)
  ML:         SageMaker Endpoint (XGBoost + LSTM Ensemble)
  GenAI:      Amazon Bedrock (Claude claude-3-sonnet)
  Alerts:     EventBridge → Lambda → SNS
  Monitoring: CloudWatch Dashboards + Alarms

Install: pip install aws-cdk-lib constructs
Deploy:  cdk deploy --all
"""

import aws_cdk as cdk
from aws_cdk import (
    Stack, Duration, RemovalPolicy, CfnOutput,
    aws_s3 as s3,
    aws_lambda as lambda_,
    aws_apigateway as apigw,
    aws_dynamodb as dynamodb,
    aws_events as events,
    aws_events_targets as targets,
    aws_sns as sns,
    aws_sns_subscriptions as sns_subs,
    aws_iam as iam,
    aws_cloudwatch as cw,
    aws_cloudfront as cloudfront,
    aws_cloudfront_origins as origins,
    aws_sagemaker as sagemaker,
    aws_logs as logs,
)
from constructs import Construct


# =============================================================
#  MAIN STACK
# =============================================================
class FoodPulseStack(Stack):

    def __init__(self, scope: Construct, construct_id: str, **kwargs):
        super().__init__(scope, construct_id, **kwargs)

        # ── S3 Data Lake ──────────────────────────────────────
        data_lake = s3.Bucket(
            self, "DataLake",
            bucket_name=f"foodpulse-data-lake-{self.account}",
            versioned=True,
            removal_policy=RemovalPolicy.RETAIN,
            lifecycle_rules=[
                s3.LifecycleRule(
                    id="raw-expiry",
                    prefix="raw/",
                    expiration=Duration.days(90),
                    transitions=[
                        s3.Transition(
                            storage_class=s3.StorageClass.INFREQUENT_ACCESS,
                            transition_after=Duration.days(30)
                        )
                    ]
                ),
                s3.LifecycleRule(
                    id="processed-expiry",
                    prefix="processed/",
                    expiration=Duration.days(365)
                ),
            ],
            cors=[s3.CorsRule(
                allowed_methods=[s3.HttpMethods.GET, s3.HttpMethods.PUT, s3.HttpMethods.POST],
                allowed_origins=["*"],
                allowed_headers=["*"]
            )],
            server_access_logs_prefix="access-logs/",
            block_public_access=s3.BlockPublicAccess.BLOCK_ALL,
            encryption=s3.BucketEncryption.S3_MANAGED,
        )

        # Frontend hosting bucket
        frontend_bucket = s3.Bucket(
            self, "FrontendBucket",
            bucket_name=f"foodpulse-frontend-{self.account}",
            removal_policy=RemovalPolicy.DESTROY,
            block_public_access=s3.BlockPublicAccess.BLOCK_ALL,
        )

        # ── DynamoDB Tables ───────────────────────────────────
        orders_table = dynamodb.Table(
            self, "OrdersTable",
            table_name="foodpulse-orders",
            partition_key=dynamodb.Attribute(name="order_id", type=dynamodb.AttributeType.STRING),
            billing_mode=dynamodb.BillingMode.PAY_PER_REQUEST,
            removal_policy=RemovalPolicy.RETAIN,
            time_to_live_attribute="ttl",
            point_in_time_recovery=True,
            stream=dynamodb.StreamViewType.NEW_AND_OLD_IMAGES,
        )
        # GSI: query by restaurant + date
        orders_table.add_global_secondary_index(
            index_name="restaurant-date-index",
            partition_key=dynamodb.Attribute(name="restaurant_id", type=dynamodb.AttributeType.STRING),
            sort_key=dynamodb.Attribute(name="date", type=dynamodb.AttributeType.STRING),
        )

        inventory_table = dynamodb.Table(
            self, "InventoryTable",
            table_name="foodpulse-inventory",
            partition_key=dynamodb.Attribute(name="pk", type=dynamodb.AttributeType.STRING),
            sort_key=dynamodb.Attribute(name="sk", type=dynamodb.AttributeType.STRING),
            billing_mode=dynamodb.BillingMode.PAY_PER_REQUEST,
            removal_policy=RemovalPolicy.RETAIN,
            time_to_live_attribute="ttl",
        )

        kpi_table = dynamodb.Table(
            self, "KPITable",
            table_name="foodpulse-kpis",
            partition_key=dynamodb.Attribute(name="pk", type=dynamodb.AttributeType.STRING),
            billing_mode=dynamodb.BillingMode.PAY_PER_REQUEST,
            removal_policy=RemovalPolicy.RETAIN,
            time_to_live_attribute="ttl",
        )

        # ── SNS Topic ─────────────────────────────────────────
        alert_topic = sns.Topic(
            self, "AlertTopic",
            display_name="FoodPulse Inventory Alerts",
            topic_name="foodpulse-alerts",
        )

        # ── IAM Role for Lambda ───────────────────────────────
        lambda_role = iam.Role(
            self, "LambdaRole",
            assumed_by=iam.ServicePrincipal("lambda.amazonaws.com"),
            managed_policies=[
                iam.ManagedPolicy.from_aws_managed_policy_name("service-role/AWSLambdaBasicExecutionRole"),
            ],
        )

        # Grant permissions
        data_lake.grant_read_write(lambda_role)
        frontend_bucket.grant_read(lambda_role)
        orders_table.grant_read_write_data(lambda_role)
        inventory_table.grant_read_write_data(lambda_role)
        kpi_table.grant_read_write_data(lambda_role)
        alert_topic.grant_publish(lambda_role)

        lambda_role.add_to_policy(iam.PolicyStatement(
            effect=iam.Effect.ALLOW,
            actions=[
                "bedrock:InvokeModel",
                "bedrock:InvokeModelWithResponseStream",
            ],
            resources=["arn:aws:bedrock:*::foundation-model/anthropic.claude-3-sonnet-20240229-v1:0"]
        ))
        lambda_role.add_to_policy(iam.PolicyStatement(
            effect=iam.Effect.ALLOW,
            actions=["sagemaker:InvokeEndpoint"],
            resources=["*"]
        ))

        # ── Lambda Layer (shared dependencies) ───────────────
        lambda_layer = lambda_.LayerVersion(
            self, "DependenciesLayer",
            code=lambda_.Code.from_asset("lambda_layer/"),
            compatible_runtimes=[lambda_.Runtime.PYTHON_3_12],
            description="FoodPulse shared dependencies (boto3, pandas, etc.)",
        )

        # ── Environment variables (shared) ────────────────────
        common_env = {
            "S3_BUCKET": data_lake.bucket_name,
            "ORDERS_TABLE": orders_table.table_name,
            "INVENTORY_TABLE": inventory_table.table_name,
            "KPI_TABLE": kpi_table.table_name,
            "SNS_TOPIC_ARN": alert_topic.topic_arn,
            "SAGEMAKER_ENDPOINT": "foodpulse-demand-predictor",
            "POWERTOOLS_SERVICE_NAME": "foodpulse",
            "LOG_LEVEL": "INFO",
        }

        # ── Lambda Functions ──────────────────────────────────
        lambda_code = lambda_.Code.from_asset("backend/")

        order_ingest_fn = lambda_.Function(
            self, "OrderIngestFn",
            function_name="foodpulse-order-ingest",
            runtime=lambda_.Runtime.PYTHON_3_12,
            code=lambda_code,
            handler="lambda_functions.lambda_order_ingest",
            role=lambda_role,
            layers=[lambda_layer],
            environment=common_env,
            timeout=Duration.seconds(30),
            memory_size=512,
            reserved_concurrent_executions=100,
            log_retention=logs.RetentionDays.ONE_MONTH,
            description="Ingests food orders from API Gateway → DynamoDB + S3",
        )

        demand_predict_fn = lambda_.Function(
            self, "DemandPredictFn",
            function_name="foodpulse-demand-predict",
            runtime=lambda_.Runtime.PYTHON_3_12,
            code=lambda_code,
            handler="lambda_functions.lambda_demand_predict",
            role=lambda_role,
            layers=[lambda_layer],
            environment=common_env,
            timeout=Duration.minutes(5),
            memory_size=1024,
            description="Runs demand predictions via SageMaker (scheduled every 6h)",
        )

        inventory_alert_fn = lambda_.Function(
            self, "InventoryAlertFn",
            function_name="foodpulse-inventory-alert",
            runtime=lambda_.Runtime.PYTHON_3_12,
            code=lambda_code,
            handler="lambda_functions.lambda_inventory_alert",
            role=lambda_role,
            layers=[lambda_layer],
            environment=common_env,
            timeout=Duration.minutes(5),
            memory_size=512,
            description="GenAI Daily Specials generator + inventory expiry alerts",
        )

        chatbot_fn = lambda_.Function(
            self, "ChatbotFn",
            function_name="foodpulse-chatbot",
            runtime=lambda_.Runtime.PYTHON_3_12,
            code=lambda_code,
            handler="lambda_functions.lambda_chatbot",
            role=lambda_role,
            layers=[lambda_layer],
            environment=common_env,
            timeout=Duration.seconds(60),
            memory_size=512,
            description="AI chatbot powered by Bedrock Claude",
        )

        dashboard_fn = lambda_.Function(
            self, "DashboardFn",
            function_name="foodpulse-dashboard",
            runtime=lambda_.Runtime.PYTHON_3_12,
            code=lambda_code,
            handler="lambda_functions.lambda_get_dashboard",
            role=lambda_role,
            layers=[lambda_layer],
            environment=common_env,
            timeout=Duration.seconds(15),
            memory_size=256,
        )

        # ── EventBridge Schedules ─────────────────────────────
        # Demand prediction every 6 hours
        events.Rule(
            self, "PredictSchedule",
            schedule=events.Schedule.cron(hour="*/6", minute="0"),
            targets=[targets.LambdaFunction(demand_predict_fn)],
            description="Trigger demand prediction pipeline every 6 hours",
        )

        # Inventory alert every 6 hours
        events.Rule(
            self, "InventoryAlertSchedule",
            schedule=events.Schedule.cron(hour="*/6", minute="15"),
            targets=[targets.LambdaFunction(inventory_alert_fn)],
            description="Check inventory expiry and generate Daily Specials",
        )

        # ── API Gateway ───────────────────────────────────────
        api = apigw.RestApi(
            self, "FoodPulseAPI",
            rest_api_name="FoodPulse API",
            description="Food Order Analytics Platform REST API",
            default_cors_preflight_options=apigw.CorsOptions(
                allow_origins=apigw.Cors.ALL_ORIGINS,
                allow_methods=apigw.Cors.ALL_METHODS,
                allow_headers=["Content-Type", "Authorization", "X-Api-Key"],
            ),
            deploy_options=apigw.StageOptions(
                stage_name="v1",
                throttling_rate_limit=1000,
                throttling_burst_limit=500,
                logging_level=apigw.MethodLoggingLevel.INFO,
                metrics_enabled=True,
                tracing_enabled=True,
            ),
        )

        # Create API key + usage plan
        api_key = api.add_api_key("FoodPulseApiKey", api_key_name="foodpulse-api-key")
        plan = api.add_usage_plan(
            "UsagePlan",
            name="FoodPulse Standard",
            throttle=apigw.ThrottleSettings(rate_limit=1000, burst_limit=500),
            quota=apigw.QuotaSettings(limit=1_000_000, period=apigw.Period.MONTH),
        )
        plan.add_api_key(api_key)
        plan.add_api_stage(stage=api.deployment_stage)

        # API routes
        integration = lambda_.Function  # just for type hint

        orders_resource = api.root.add_resource("orders")
        orders_resource.add_method("POST", apigw.LambdaIntegration(order_ingest_fn), api_key_required=True)
        orders_resource.add_method("GET", apigw.LambdaIntegration(dashboard_fn))

        chat_resource = api.root.add_resource("chat")
        chat_resource.add_method("POST", apigw.LambdaIntegration(chatbot_fn))

        dashboard_resource = api.root.add_resource("dashboard")
        dashboard_resource.add_method("GET", apigw.LambdaIntegration(dashboard_fn))

        predict_resource = api.root.add_resource("predict")
        predict_resource.add_method("POST", apigw.LambdaIntegration(demand_predict_fn), api_key_required=True)

        inventory_resource = api.root.add_resource("inventory")
        alert_resource = inventory_resource.add_resource("alert")
        alert_resource.add_method("POST", apigw.LambdaIntegration(inventory_alert_fn), api_key_required=True)

        # ── CloudFront Distribution ───────────────────────────
        distribution = cloudfront.Distribution(
            self, "CDN",
            default_behavior=cloudfront.BehaviorOptions(
                origin=origins.S3Origin(frontend_bucket),
                viewer_protocol_policy=cloudfront.ViewerProtocolPolicy.REDIRECT_TO_HTTPS,
                cache_policy=cloudfront.CachePolicy.CACHING_OPTIMIZED,
            ),
            additional_behaviors={
                "/api/*": cloudfront.BehaviorOptions(
                    origin=origins.HttpOrigin(
                        f"{api.rest_api_id}.execute-api.{self.region}.amazonaws.com",
                        origin_path="/v1",
                    ),
                    viewer_protocol_policy=cloudfront.ViewerProtocolPolicy.HTTPS_ONLY,
                    cache_policy=cloudfront.CachePolicy.CACHING_DISABLED,
                    allowed_methods=cloudfront.AllowedMethods.ALLOW_ALL,
                    origin_request_policy=cloudfront.OriginRequestPolicy.ALL_VIEWER_EXCEPT_HOST_HEADER,
                )
            },
            default_root_object="index.html",
            error_responses=[
                cloudfront.ErrorResponse(http_status=404, response_page_path="/index.html", response_http_status=200)
            ],
        )

        # ── CloudWatch Dashboard ───────────────────────────────
        dashboard = cw.Dashboard(self, "MonitoringDashboard", dashboard_name="FoodPulse")
        dashboard.add_widgets(
            cw.GraphWidget(
                title="Lambda Invocations",
                left=[
                    order_ingest_fn.metric_invocations(statistic="Sum", period=Duration.minutes(5)),
                    chatbot_fn.metric_invocations(statistic="Sum", period=Duration.minutes(5)),
                ],
                width=12
            ),
            cw.GraphWidget(
                title="Lambda Errors",
                left=[
                    order_ingest_fn.metric_errors(statistic="Sum"),
                    chatbot_fn.metric_errors(statistic="Sum"),
                ],
                width=12
            ),
            cw.GraphWidget(
                title="API Gateway Requests",
                left=[api.metric_count(statistic="Sum")],
                width=12
            ),
            cw.GraphWidget(
                title="DynamoDB Consumed Capacity",
                left=[orders_table.metric_consumed_read_capacity_units()],
                width=12
            ),
        )

        # ── CloudWatch Alarms ──────────────────────────────────
        cw.Alarm(
            self, "OrderIngestErrorAlarm",
            alarm_name="foodpulse-order-ingest-errors",
            metric=order_ingest_fn.metric_errors(statistic="Sum", period=Duration.minutes(5)),
            threshold=5,
            evaluation_periods=1,
            alarm_description="Order ingest Lambda errors > 5 in 5 minutes",
        )

        cw.Alarm(
            self, "HighLatencyAlarm",
            alarm_name="foodpulse-high-latency",
            metric=order_ingest_fn.metric_duration(statistic="p99", period=Duration.minutes(5)),
            threshold=5000,
            evaluation_periods=2,
            alarm_description="P99 Lambda duration > 5s",
        )

        # ── Outputs ───────────────────────────────────────────
        CfnOutput(self, "APIEndpoint", value=api.url, description="REST API Base URL")
        CfnOutput(self, "CloudFrontURL", value=f"https://{distribution.distribution_domain_name}", description="Frontend URL")
        CfnOutput(self, "DataLakeBucket", value=data_lake.bucket_name)
        CfnOutput(self, "AlertTopicArn", value=alert_topic.topic_arn)


# =============================================================
#  CDK APP
# =============================================================
app = cdk.App()

FoodPulseStack(
    app, "FoodPulseStack",
    env=cdk.Environment(
        account=app.node.try_get_context("account") or "123456789012",
        region=app.node.try_get_context("region") or "ap-south-1",
    ),
    description="FoodPulse — AI-powered Food Demand Analytics Platform"
)

app.synth()
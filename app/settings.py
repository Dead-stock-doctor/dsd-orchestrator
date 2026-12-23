"""Settings for orchestrator, read from the environment (see .env.example)."""
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    env: str = "dev"
    log_level: str = "INFO"
    database_url: str = "postgresql+asyncpg://dsd:dsd@db:5432/dsd"
    redis_url: str = "redis://redis:6379/0"
    simulator_url: str = "http://simulator:8004"
    inventory_url: str = "http://inventory:8002"
    domain_mcp_url: str = "http://domain_mcp:8101"
    pricing_agent_url: str = "http://pricing_agent:8201"
    bundle_agent_url: str = "http://bundle_agent:8202"
    loyalty_agent_url: str = "http://loyalty_agent:8203"
    b2b_agent_url: str = "http://b2b_agent:8204"
    memory_url: str = "http://memory:8005"
    learning_url: str = "http://learning:8006"
    azure_openai_endpoint: str = ""
    azure_openai_api_key: str = ""
    azure_openai_api_version: str = ""
    azure_openai_chat_mini: str = "gpt-4o-mini"


settings = Settings()

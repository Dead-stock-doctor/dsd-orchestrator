"""Settings for orchestrator, read from the environment (see .env.example)."""
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

from dsd_common.secrets import load_key_vault

load_key_vault()  # D52: secrets from Azure Key Vault when AZURE_KEYVAULT_URL is set, else .env

AgentName = Literal["shelf_price", "bundle", "loyalty", "b2b"]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    env: str = "dev"
    log_level: str = "INFO"
    database_url: str = "postgresql+asyncpg://dsd:dsd@db:5432/dsd"
    redis_url: str = "redis://redis:6379/0"
    store_id: str = "store-1"
    simulator_url: str = "http://simulator:8004"
    inventory_url: str = "http://inventory:8002"
    domain_mcp_url: str = "http://domain_mcp:8101"
    # D59: approved actions go out through the execution tool servers. false: straight to the simulator's labels.
    dispatch_via_mcp: bool = True
    pos_esl_mcp_url: str = "http://pos_esl_mcp:8105"
    outreach_mcp_url: str = "http://outreach_mcp:8104"
    pricing_agent_url: str = "http://pricing_agent:8201"
    bundle_agent_url: str = "http://bundle_agent:8202"
    loyalty_agent_url: str = "http://loyalty_agent:8203"
    b2b_agent_url: str = "http://b2b_agent:8204"

    # Loyalty and B2B are stretch services. Add them here, as a JSON list, once they run.
    agents: list[AgentName] = ["shelf_price", "bundle"]
    agent_timeout_s: float = 20.0
    max_parallel_runs: int = 8

    # Starting values from docs/spec/04-algorithms.md, all fractions.
    max_cut: float = Field(default=0.5, ge=0, le=1)
    auto_max_cut: float = Field(default=0.3, ge=0, le=1)
    step: float = Field(default=0.05, gt=0, le=1)
    auto_max_batch_value: float = 5000.0
    auto_min_confidence: float = 0.7
    below_cost_within_hours: float = Field(default=6, ge=0)
    morning_plan_until_hour: int = 10  # checkpoints before this hour are the morning plan

    @property
    def agent_urls(self) -> dict[str, str]:
        urls = {
            "shelf_price": self.pricing_agent_url,
            "bundle": self.bundle_agent_url,
            "loyalty": self.loyalty_agent_url,
            "b2b": self.b2b_agent_url,
        }
        return {name: urls[name] for name in self.agents}


settings = Settings()

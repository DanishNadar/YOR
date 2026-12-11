from alembic import context
from sqlalchemy import engine_from_config, pool

from app import models  # noqa: F401
from app.db import Base
from app.settings import getSettings

config = context.config
config.set_main_option("sqlalchemy.url", getSettings().databaseUrl.replace("%", "%%"))
targetMetadata = Base.metadata


def runOffline() -> None:
    context.configure(url=config.get_main_option("sqlalchemy.url"), target_metadata=targetMetadata, literal_binds=True, render_as_batch=True)
    with context.begin_transaction():
        context.run_migrations()


def runOnline() -> None:
    engine = engine_from_config(config.get_section(config.config_ini_section, {}), prefix="sqlalchemy.", poolclass=pool.NullPool)
    with engine.connect() as connection:
        context.configure(connection=connection, target_metadata=targetMetadata, render_as_batch=True, compare_type=True)
        with context.begin_transaction():
            context.run_migrations()


if context.is_offline_mode():
    runOffline()
else:
    runOnline()

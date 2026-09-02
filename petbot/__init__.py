import yaml
from pathlib import Path


if not "PETBOT_DIR" in globals():
    PETBOT_DIR = Path(__file__).parent.absolute()

CONFIG_PATH = PETBOT_DIR / "config.yml"
CONFIG_PATH_TEMPLATE = PETBOT_DIR / "config_TEMPLATE.yml"
GIT_ROOT_DIR = PETBOT_DIR.parent.absolute()
PROMPT_PATH = PETBOT_DIR / "prompts.yml"


# Useful to do it only once especially if filesystem is slow
# as it is sometimes the case at UFAL distributed file-system
# CONFIG is meant to be read-only -> DO NOT UPDATE ITS VALUES!
if not "CONFIG" in globals():
    assert CONFIG_PATH.exists(), f"Missing config file: {CONFIG_PATH}.\n\nCopy {CONFIG_PATH_TEMPLATE} to {CONFIG_PATH} and UPDATE the values!"
    with open(CONFIG_PATH, encoding='utf-8') as f:
        CONFIG = yaml.safe_load(f)

if not "PROMPTS" in globals():
    assert PROMPT_PATH.exists(), f"Missing prompt file: {PROMPT_PATH}"
    with open(PROMPT_PATH, encoding='utf-8') as f:
        PROMPTS = yaml.safe_load(f)

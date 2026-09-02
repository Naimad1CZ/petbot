#!/usr/bin/env python3

import logging
import click
from flask.cli import FlaskGroup


def create_app(**kwargs):
    import os
    import socket
    import coloredlogs
    from petbot.server import app
    from petbot import CONFIG, GIT_ROOT_DIR
    from os import environ

    app.config.update(CONFIG)
    app.config["root_dir"] = GIT_ROOT_DIR

    if socket.gethostname() == "demo":
        # this is needed because quest access ws://demo:8080/XY
        assert app.config["port"] in [8080, 8081]
        # environ["FLASK_RUN_HOST"] == "0.0.0.0"
    # assert app.config["port"] == int(environ["FLASK_RUN_PORT"]), f"Port mismatch: {app.config['port']} != {environ['FLASK_RUN_PORT']}"

    if CONFIG.get("debug", False) is False:
        logging.getLogger("werkzeug").disabled = True

    logging.getLogger("urllib3.connectionpool").setLevel(logging.INFO)

    logger = logging.getLogger(__name__)
    logger.info("Application ready")

    file_handler = logging.FileHandler("error.log")
    file_handler.setLevel(logging.ERROR)

    logging.basicConfig(
        format="%(levelname)s (%(filename)s:%(lineno)d) - %(message)s",
        level=app.config.get("logging_level", "INFO"),
        handlers=[file_handler, logging.StreamHandler()],
    )
    logger = logging.getLogger(__name__)
    coloredlogs.install(
        level=app.config.get("logging_level", "INFO"),
        logger=logger,
        fmt="%(asctime)s %(levelname)s %(filename)s:%(lineno)d %(message)s",
    )
    if CONFIG.get("debug", False):
        coloredlogs.install(
            level="DEBUG",
            logger=logger,
            fmt="%(asctime)s %(levelname)s %(filename)s:%(lineno)d %(message)s",
            level_styles={'debug': {'color': 'yellow'}},
        )


    app.config.update(SECRET_KEY=os.urandom(24))

    return app


@click.group(cls=FlaskGroup, create_app=create_app)
def run():
    pass

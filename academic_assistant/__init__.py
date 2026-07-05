from flask import Flask
from werkzeug.exceptions import RequestEntityTooLarge

from .config import Config
from .routes import main


def create_app():
    app = Flask(__name__)
    app.config.from_object(Config)
    app.register_blueprint(main)

    @app.errorhandler(RequestEntityTooLarge)
    def file_too_large(_error):
        return "Uploaded file is too large.", 413

    return app

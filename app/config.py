import os
class Settings:
    def __init__(self):
        self.app_name = "Luna Light 1"
        self.version = "1.0-scratch"
        self.host = "0.0.0.0"
        self.port = int(os.getenv("PORT", "8000"))
settings = Settings()

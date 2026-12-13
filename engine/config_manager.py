
"""
Project Zero - Configuration Manager
Version: 0.2

Manages Project Zero application settings.

Features:
- Saves settings between launches
- Loads settings automatically
- Supports Windows, macOS, Linux and Raspberry Pi OS
- Provides default settings
- Validates setting values
- Supports updating individual settings
- Supports updating multiple settings
- Supports resetting settings to defaults
- Handles missing or damaged configuration files
- Supports the Version 0.1 configuration format
- Keeps GitHub credentials out of the configuration file
"""

import json
import os
import platform
import warnings

from copy import deepcopy
from pathlib import Path


class ConfigManager:

    VERSION = "0.2"

    DEFAULT_SETTINGS = {
        "general": {
            "theme": "dark",
            "confirm_exit": True
        },

        "engine": {
            "search_depth": 2,
            "thinking_time_seconds": 5.0,
            "use_neural": True,
            "neural_evaluation_weight": 0.25
        },

        "stockfish": {
            "auto_detect": True,
            "path": None
        },

        "battle": {
            "games": 10,
            "search_depth": 2,
            "time_limit_seconds": 1.0
        },

        "github": {
            "sync_enabled": True,
            "sync_interval_seconds": 300
        }
    }

    def __init__(self, config_path=None):

        self.config_path = (
            Path(config_path)
            if config_path is not None
            else self.get_default_config_path()
        )

        self.settings = deepcopy(self.DEFAULT_SETTINGS)
        self.last_error = None

        self.load()

    # --------------------------------------------------
    # CONFIGURATION FILE LOCATION
    # --------------------------------------------------

    @staticmethod
    def get_default_config_path():

        system = platform.system()

        if system == "Windows":

            base = os.environ.get("APPDATA")

            if base:
                return (
                    Path(base)
                    / "ProjectZero"
                    / "config.json"
                )

            return (
                Path.home()
                / "AppData"
                / "Roaming"
                / "ProjectZero"
                / "config.json"
            )

        if system == "Darwin":

            return (
                Path.home()
                / "Library"
                / "Application Support"
                / "ProjectZero"
                / "config.json"
            )

        return (
            Path.home()
            / ".config"
            / "project-zero"
            / "config.json"
        )

    # --------------------------------------------------
    # SETTINGS VALIDATION
    # --------------------------------------------------

    @staticmethod
    def validate_setting(key, value):

        if key == "general.theme":

            if value not in ("dark", "light"):
                raise ValueError(
                    "Theme must be 'dark' or 'light'."
                )

        elif key == "general.confirm_exit":

            if not isinstance(value, bool):
                raise ValueError(
                    "confirm_exit must be True or False."
                )

        elif key == "engine.search_depth":

            if type(value) is not int or not 1 <= value <= 8:
                raise ValueError(
                    "Search depth must be an integer from 1 to 8."
                )

        elif key == "engine.thinking_time_seconds":

            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not 0.1 <= value <= 120
            ):
                raise ValueError(
                    "Thinking time must be between 0.1 and 120 seconds."
                )

        elif key == "engine.use_neural":

            if not isinstance(value, bool):
                raise ValueError(
                    "use_neural must be True or False."
                )

        elif key == "engine.neural_evaluation_weight":

            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not 0 <= value <= 1
            ):
                raise ValueError(
                    "Neural evaluation weight must be between 0 and 1."
                )

        elif key == "stockfish.auto_detect":

            if not isinstance(value, bool):
                raise ValueError(
                    "auto_detect must be True or False."
                )

        elif key == "stockfish.path":

            if value is not None and (
                not isinstance(value, str) or not value.strip()
            ):
                raise ValueError(
                    "Stockfish path must be a non-empty string or None."
                )

        elif key == "battle.games":

            if (
                type(value) is not int
                or not 2 <= value <= 100
                or value % 2 != 0
            ):
                raise ValueError(
                    "Battle games must be an even number from 2 to 100."
                )

        elif key == "battle.search_depth":

            if type(value) is not int or not 1 <= value <= 8:
                raise ValueError(
                    "Battle search depth must be from 1 to 8."
                )

        elif key == "battle.time_limit_seconds":

            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not 0.1 <= value <= 120
            ):
                raise ValueError(
                    "Battle time must be between 0.1 and 120 seconds."
                )

        elif key == "github.sync_enabled":

            if not isinstance(value, bool):
                raise ValueError(
                    "sync_enabled must be True or False."
                )

        elif key == "github.sync_interval_seconds":

            if type(value) is not int or not 60 <= value <= 86400:
                raise ValueError(
                    "GitHub sync interval must be from 60 to 86400 seconds."
                )

        else:

            raise ValueError(
                f"Unknown configuration setting: {key}"
            )

        return value

    # --------------------------------------------------
    # INTERNAL SETTINGS HELPERS
    # --------------------------------------------------

    def _get_nested(self, key):

        parts = key.split(".")
        current = self.settings

        for part in parts:

            if (
                not isinstance(current, dict)
                or part not in current
            ):
                raise KeyError(
                    f"Unknown setting: {key}"
                )

            current = current[part]

        return current

    def _set_nested(self, key, value):

        parts = key.split(".")
        current = self.settings

        for part in parts[:-1]:

            if (
                part not in current
                or not isinstance(current[part], dict)
            ):
                raise KeyError(
                    f"Unknown setting: {key}"
                )

            current = current[part]

        current[parts[-1]] = value

    def _merge_settings(self, loaded, defaults, prefix=""):

        if not isinstance(loaded, dict):
            return

        for key, default_value in defaults.items():

            full_key = (
                f"{prefix}.{key}"
                if prefix
                else key
            )

            if key not in loaded:
                continue

            loaded_value = loaded[key]

            if isinstance(default_value, dict):

                if isinstance(loaded_value, dict):

                    self._merge_settings(
                        loaded_value,
                        default_value,
                        full_key
                    )

            else:

                try:

                    self.validate_setting(
                        full_key,
                        loaded_value
                    )

                    self._set_nested(
                        full_key,
                        loaded_value
                    )

                except (ValueError, KeyError) as error:

                    warnings.warn(
                        f"Ignoring invalid setting "
                        f"'{full_key}': {error}"
                    )

    # --------------------------------------------------
    # LOAD SETTINGS
    # --------------------------------------------------

    def load(self):

        self.settings = deepcopy(
            self.DEFAULT_SETTINGS
        )

        self.last_error = None

        if not self.config_path.exists():
            return self.settings

        try:

            with self.config_path.open(
                "r",
                encoding="utf-8"
            ) as config_file:

                loaded_data = json.load(config_file)

            if not isinstance(loaded_data, dict):
                raise ValueError(
                    "Configuration file must contain a JSON object."
                )

            # Version 0.2 stores settings inside "settings".
            # Version 0.1 may have stored them at the top level.

            if isinstance(loaded_data.get("settings"), dict):

                loaded_settings = loaded_data["settings"]

            else:

                loaded_settings = loaded_data

            self._merge_settings(
                loaded_settings,
                self.DEFAULT_SETTINGS
            )

        except (
            OSError,
            json.JSONDecodeError,
            ValueError
        ) as error:

            self.last_error = str(error)

            warnings.warn(
                "Could not load Project Zero settings. "
                "Default settings will be used. "
                f"Details: {error}"
            )

        return self.settings

    # --------------------------------------------------
    # VALIDATE ALL SETTINGS
    # --------------------------------------------------

    def validate_all(self):

        def check(data, prefix=""):

            for key, value in data.items():

                full_key = (
                    f"{prefix}.{key}"
                    if prefix
                    else key
                )

                if isinstance(value, dict):

                    check(value, full_key)

                else:

                    self.validate_setting(
                        full_key,
                        value
                    )

        check(self.settings)

        return True

    # --------------------------------------------------
    # SAVE SETTINGS
    # --------------------------------------------------

    def save(self):

        temporary_path = self.config_path.with_suffix(
            ".tmp"
        )

        try:

            self.validate_all()

            self.config_path.parent.mkdir(
                parents=True,
                exist_ok=True
            )

            save_data = {
                "version": self.VERSION,
                "settings": self.settings
            }

            with temporary_path.open(
                "w",
                encoding="utf-8"
            ) as config_file:

                json.dump(
                    save_data,
                    config_file,
                    indent=4
                )

            # Replace the old file only after the new
            # configuration has been written successfully.

            temporary_path.replace(
                self.config_path
            )

            self.last_error = None

            return True

        except (
            OSError,
            TypeError,
            ValueError
        ) as error:

            self.last_error = str(error)

            warnings.warn(
                "Could not save Project Zero settings: "
                f"{error}"
            )

            try:

                if temporary_path.exists():
                    temporary_path.unlink()

            except OSError:
                pass

            return False

    # --------------------------------------------------
    # GET A SETTING
    # --------------------------------------------------

    def get(self, key, default=None):

        try:

            return deepcopy(
                self._get_nested(key)
            )

        except KeyError:

            return default

    # --------------------------------------------------
    # UPDATE A SETTING
    # --------------------------------------------------

    def set(self, key, value, save=True):

        self.validate_setting(key, value)

        self._get_nested(key)

        self._set_nested(key, value)

        if save:
            return self.save()

        return True

    # --------------------------------------------------
    # UPDATE MULTIPLE SETTINGS
    # --------------------------------------------------

    def update(self, settings, save=True):

        if not isinstance(settings, dict):
            raise TypeError(
                "Settings must be supplied as a dictionary."
            )

        updates = []

        def collect(data, prefix=""):

            for key, value in data.items():

                full_key = (
                    f"{prefix}.{key}"
                    if prefix
                    else key
                )

                if isinstance(value, dict):

                    collect(value, full_key)

                else:

                    self.validate_setting(
                        full_key,
                        value
                    )

                    self._get_nested(full_key)

                    updates.append(
                        (full_key, value)
                    )

        # Validate everything before changing anything.

        collect(settings)

        for key, value in updates:

            self._set_nested(
                key,
                value
            )

        if save:
            return self.save()

        return True

    # --------------------------------------------------
    # GET ALL SETTINGS
    # --------------------------------------------------

    def get_all(self):

        return deepcopy(
            self.settings
        )

    # --------------------------------------------------
    # RESET SETTINGS
    # --------------------------------------------------

    def reset(self, save=True):

        self.settings = deepcopy(
            self.DEFAULT_SETTINGS
        )

        if save:
            return self.save()

        return True

    # --------------------------------------------------
    # CONFIGURATION INFORMATION
    # --------------------------------------------------

    def get_config_information(self):

        return {
            "version": self.VERSION,
            "config_path": str(self.config_path),
            "file_exists": self.config_path.exists(),
            "last_error": self.last_error
        }


# =====================================================
# SHARED CONFIGURATION MANAGER
# =====================================================

_config_manager = None


def get_config_manager():

    global _config_manager

    if _config_manager is None:

        _config_manager = ConfigManager()

    return _config_manager


# =====================================================
# COMMAND LINE INFORMATION
# =====================================================

if __name__ == "__main__":

    manager = get_config_manager()

    information = manager.get_config_information()

    print("\nProject Zero Configuration Manager")
    print("----------------------------------")

    print(
        "Version:",
        information["version"]
    )

    print(
        "Configuration file:",
        information["config_path"]
    )

    print(
        "File exists:",
        information["file_exists"]
    )

    print("\nCurrent settings:")

    print(
        json.dumps(
            manager.get_all(),
            indent=4
        )
    )

    if information["last_error"]:

        print("\nConfiguration warning:")

        print(
            information["last_error"]
        )

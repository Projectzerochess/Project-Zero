
"""
Project Zero - GitHub Synchronisation
Version: 0.1

Automatically uploads and downloads chess games
between Project Zero and its GitHub repository.

Environment variables:
    PZ_GITHUB_TOKEN
    PZ_GITHUB_REPO
    PZ_GITHUB_BRANCH

Example:
    PZ_GITHUB_REPO=your-account/Project-Zero
    PZ_GITHUB_BRANCH=main
"""

import argparse
import base64
import json
import os
import threading
import time

from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import quote
from urllib.request import Request, urlopen


PROJECT_ROOT = Path(__file__).resolve().parent.parent

GAME_FOLDERS = {
    "stockfish": PROJECT_ROOT / "games" / "stockfish",
    "human": PROJECT_ROOT / "games" / "human",
    "imported": PROJECT_ROOT / "games" / "imported",
}

API_URL = "https://api.github.com"

DEFAULT_BRANCH = "main"
DEFAULT_INTERVAL = 300

USER_AGENT = "Project-Zero-Chess-AI"


class GitHubSyncError(Exception):
    """Raised when GitHub synchronisation fails."""


class GitHubSync:
    """Handles communication between Project Zero and GitHub."""

    def __init__(self):
        self.token = os.environ.get("PZ_GITHUB_TOKEN")
        self.repository = os.environ.get("PZ_GITHUB_REPO")
        self.branch = os.environ.get(
            "PZ_GITHUB_BRANCH", DEFAULT_BRANCH
        )

        if not self.token:
            raise GitHubSyncError(
                "PZ_GITHUB_TOKEN environment variable is missing."
            )

        if not self.repository or "/" not in self.repository:
            raise GitHubSyncError(
                "PZ_GITHUB_REPO must be in owner/repository format."
            )

        self.api_repository = (
            f"{API_URL}/repos/{self.repository}"
        )

    def request(self, url, method="GET", data=None):
        """Send an authenticated GitHub API request."""

        headers = {
            "Authorization": f"Bearer {self.token}",
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
            "User-Agent": USER_AGENT,
        }

        body = None

        if data is not None:
            headers["Content-Type"] = "application/json"
            body = json.dumps(data).encode("utf-8")

        request = Request(
            url,
            data=body,
            headers=headers,
            method=method
        )

        try:
            with urlopen(request, timeout=30) as response:
                response_data = response.read()

                if not response_data:
                    return None

                return json.loads(
                    response_data.decode("utf-8")
                )

        except HTTPError as error:
            details = error.read().decode(
                "utf-8", errors="replace"
            )

            if error.code == 404:
                return None

            raise GitHubSyncError(
                f"GitHub returned HTTP {error.code}: {details}"
            ) from error

        except (URLError, TimeoutError, OSError) as error:
            raise GitHubSyncError(
                f"Could not contact GitHub: {error}"
            ) from error

    def repository_path(self, category, filename):
        """Build a path inside the GitHub repository."""

        if category not in GAME_FOLDERS:
            raise ValueError("Unknown game category.")

        return f"games/{category}/{filename}"

    def get_remote_file(self, repository_path):
        """Retrieve file information from GitHub."""

        encoded_path = quote(repository_path, safe="/")

        url = (
            f"{self.api_repository}/contents/"
            f"{encoded_path}?ref={quote(self.branch)}"
        )

        return self.request(url)

    def upload_game(self, category, local_path):
        """Upload one PGN game to GitHub."""

        repository_path = self.repository_path(
            category, local_path.name
        )

        file_contents = local_path.read_bytes()

        remote_file = self.get_remote_file(repository_path)

        # Skip uploading an unchanged game.
        if remote_file is not None:
            remote_content = remote_file.get("content", "")

            if (
                remote_file.get("encoding") == "base64"
                and remote_content
            ):
                decoded = base64.b64decode(
                    remote_content
                )

                if decoded == file_contents:
                    return "unchanged"

        encoded_content = base64.b64encode(
            file_contents
        ).decode("ascii")

        payload = {
            "message": (
                f"Add {category} game: {local_path.name}"
            ),
            "content": encoded_content,
            "branch": self.branch,
        }

        # Include the SHA when updating an existing file.
        if remote_file is not None:
            payload["sha"] = remote_file["sha"]

        encoded_path = quote(repository_path, safe="/")

        url = (
            f"{self.api_repository}/contents/"
            f"{encoded_path}"
        )

        self.request(
            url,
            method="PUT",
            data=payload
        )

        return "uploaded"

    def download_game(self, category, filename):
        """Download one PGN game from GitHub."""

        repository_path = self.repository_path(
            category, filename
        )

        remote_file = self.get_remote_file(repository_path)

        if remote_file is None:
            return "missing"

        if remote_file.get("type") != "file":
            return "missing"

        content = remote_file.get("content", "")
        encoding = remote_file.get("encoding")

        if encoding != "base64" or not content:
            raise GitHubSyncError(
                f"Cannot decode GitHub file: {repository_path}"
            )

        file_contents = base64.b64decode(content)

        local_folder = GAME_FOLDERS[category]
        local_folder.mkdir(parents=True, exist_ok=True)

        local_path = local_folder / filename

        # Never overwrite a different local game.
        if local_path.exists():
            if local_path.read_bytes() == file_contents:
                return "unchanged"

            print(
                f"Conflict: keeping existing local file "
                f"{local_path.name}"
            )
            return "conflict"

        local_path.write_bytes(file_contents)

        return "downloaded"

    def list_remote_games(self, category):
        """List PGN games stored in a GitHub folder."""

        if category not in GAME_FOLDERS:
            raise ValueError("Unknown game category.")

        path = f"games/{category}"

        encoded_path = quote(path, safe="/")

        url = (
            f"{self.api_repository}/contents/"
            f"{encoded_path}?ref={quote(self.branch)}"
        )

        result = self.request(url)

        if result is None:
            return []

        if not isinstance(result, list):
            return []

        return [
            item["name"]
            for item in result
            if (
                item.get("type") == "file"
                and item.get("name", "").lower().endswith(".pgn")
            )
        ]

    def upload_all_games(self):
        """Upload all local PGN games."""

        uploaded = 0
        unchanged = 0

        for category, folder in GAME_FOLDERS.items():

            folder.mkdir(parents=True, exist_ok=True)

            for game_file in sorted(folder.glob("*.pgn")):

                result = self.upload_game(
                    category, game_file
                )

                if result == "uploaded":
                    uploaded += 1
                    print("Uploaded:", game_file.name)

                elif result == "unchanged":
                    unchanged += 1

        return uploaded, unchanged

    def download_all_games(self):
        """Download games that are missing locally."""

        downloaded = 0

        for category in GAME_FOLDERS:

            remote_games = self.list_remote_games(category)

            for filename in remote_games:

                result = self.download_game(
                    category, filename
                )

                if result == "downloaded":
                    downloaded += 1
                    print("Downloaded:", filename)

        return downloaded

    def sync_once(self):
        """Perform one complete synchronisation."""

        print("\nProject Zero GitHub synchronisation")

        uploaded, unchanged = self.upload_all_games()

        downloaded = self.download_all_games()

        print("\nSynchronisation complete.")
        print("Uploaded:", uploaded)
        print("Already synchronised:", unchanged)
        print("Downloaded:", downloaded)

        return {
            "uploaded": uploaded,
            "unchanged": unchanged,
            "downloaded": downloaded,
        }


def background_sync(interval=DEFAULT_INTERVAL, stop_event=None):
    """
    Repeatedly synchronise games.

    Failed synchronisations are retried at the next interval.
    Local game files are kept if GitHub is unavailable.
    """

    if stop_event is None:
        stop_event = threading.Event()

    sync = GitHubSync()

    print("Background GitHub synchronisation started.")

    while not stop_event.is_set():

        try:
            sync.sync_once()

        except GitHubSyncError as error:
            print("GitHub sync failed:", error)
            print("Local games have been kept for retry.")

        stop_event.wait(interval)


def main():
    parser = argparse.ArgumentParser(
        description="Synchronise Project Zero games with GitHub."
    )

    parser.add_argument(
        "--interval",
        type=int,
        default=DEFAULT_INTERVAL,
        help="Background synchronisation interval in seconds."
    )

    parser.add_argument(
        "--watch",
        action="store_true",
        help="Keep synchronising in the background."
    )

    args = parser.parse_args()

    if args.interval < 30:
        parser.error("Use an interval of at least 30 seconds.")

    if args.watch:
        try:
            background_sync(args.interval)

        except KeyboardInterrupt:
            print("\nBackground synchronisation stopped.")

    else:
        sync = GitHubSync()
        sync.sync_once()


if __name__ == "__main__":
    main()

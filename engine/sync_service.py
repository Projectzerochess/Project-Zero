
"""
Project Zero - GitHub Sync Service
Version: 0.3

Features:
- Background GitHub syncing
- Automatic retry every 5 minutes
- Immediate sync when requested
- Graceful handling of missing credentials
- GitHub module loaded only when needed
- Does not block the chess GUI
- GitHub is optional for standalone operation
"""

import os
import threading


class SyncService:

    def __init__(self, retry_interval=300):
        self.retry_interval = retry_interval

        self.wake_event = threading.Event()
        self.stop_event = threading.Event()

        self.worker_thread = None
        self.syncer = None

        self.missing_credentials_reported = False

    def start(self):
        if (
            self.worker_thread is not None
            and self.worker_thread.is_alive()
        ):
            return

        self.stop_event.clear()

        self.worker_thread = threading.Thread(
            target=self._run,
            daemon=True
        )

        self.worker_thread.start()
        self.trigger()

    def trigger(self):
        """Request an immediate synchronization."""
        self.wake_event.set()

    def stop(self):
        """Stop the background synchronization thread."""
        self.stop_event.set()
        self.wake_event.set()

        if (
            self.worker_thread is not None
            and self.worker_thread.is_alive()
        ):
            self.worker_thread.join(timeout=5)

    def _credentials_available(self):
        """Check whether GitHub syncing has been configured."""
        token = os.environ.get("PZ_GITHUB_TOKEN")
        repository = os.environ.get("PZ_GITHUB_REPO")

        return bool(token and repository)

    def _run(self):

        while not self.stop_event.is_set():

            self.wake_event.wait(self.retry_interval)
            self.wake_event.clear()

            if self.stop_event.is_set():
                break

            # GitHub is optional. Skip syncing if credentials
            # have not been configured.
            if not self._credentials_available():

                if not self.missing_credentials_reported:
                    print(
                        "Project Zero: GitHub sync is disabled. "
                        "Configure GitHub credentials to enable it."
                    )

                    self.missing_credentials_reported = True

                self.syncer = None
                continue

            self.missing_credentials_reported = False

            try:
                # Import GitHub support only when needed.
                from github_sync import GitHubSync

                print(
                    "Project Zero: Connecting to GitHub..."
                )

                if self.syncer is None:
                    self.syncer = GitHubSync()

                print(
                    "Project Zero: Syncing games with GitHub..."
                )

                self.syncer.sync_once()

                print(
                    "Project Zero: GitHub sync finished."
                )

            except Exception as error:
                self.syncer = None

                print(
                    f"Project Zero: GitHub sync failed: {error}"
                )

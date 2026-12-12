
"""
Project Zero - GitHub Sync Service
Version: 0.4

Features:
- Background GitHub syncing
- Automatic retry every 5 minutes
- Immediate sync when requested
- Graceful handling of missing credentials
- GitHub module loaded only when needed
- Does not block the chess GUI
- GitHub is optional for standalone operation
- Tracks synchronization status
- Records last successful synchronization
- Records synchronization errors
- Detects changed GitHub credentials
- Reconnects when configuration changes
"""

import os
import threading
from datetime import datetime, timezone


class SyncService:

    def __init__(self, retry_interval=300):

        self.retry_interval = max(1, retry_interval)

        self.wake_event = threading.Event()
        self.stop_event = threading.Event()

        self.worker_thread = None
        self.syncer = None

        self.missing_credentials_reported = False

        # Synchronization information.
        self.status = "stopped"
        self.last_sync = None
        self.last_error = None

        # Protect shared status information.
        self.status_lock = threading.Lock()

        # Track configuration changes without displaying secrets.
        self.credentials_signature = None

    # =====================================================
    # STATUS MANAGEMENT
    # =====================================================

    def _set_status(self, status, error=None):

        with self.status_lock:

            self.status = status

            if error is not None:
                self.last_error = str(error)

    def get_status(self):
        """
        Return synchronization information.

        Does not expose GitHub credentials.
        """

        with self.status_lock:

            return {
                "status": self.status,
                "last_sync": self.last_sync,
                "last_error": self.last_error,
                "running": (
                    self.worker_thread is not None
                    and self.worker_thread.is_alive()
                )
            }

    # =====================================================
    # START AND STOP
    # =====================================================

    def start(self):

        if (
            self.worker_thread is not None
            and self.worker_thread.is_alive()
        ):
            return

        self.stop_event.clear()

        self._set_status("starting")

        self.worker_thread = threading.Thread(
            target=self._run,
            name="ProjectZero-GitHubSync",
            daemon=True
        )

        self.worker_thread.start()

        # Request an initial synchronization.
        self.trigger()

    def trigger(self):
        """Request an immediate synchronization."""

        if self.stop_event.is_set():
            return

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

        if (
            self.worker_thread is None
            or not self.worker_thread.is_alive()
        ):

            self._set_status("stopped")

    # =====================================================
    # GITHUB CONFIGURATION
    # =====================================================

    def _credentials_available(self):
        """Check whether GitHub syncing has been configured."""

        token = os.environ.get("PZ_GITHUB_TOKEN")
        repository = os.environ.get("PZ_GITHUB_REPO")

        return bool(token and repository)

    def _get_credentials_signature(self):
        """
        Detect whether GitHub configuration has changed.

        The signature is kept in memory and never displayed.
        """

        return (
            os.environ.get("PZ_GITHUB_TOKEN"),
            os.environ.get("PZ_GITHUB_REPO"),
            os.environ.get("PZ_GITHUB_BRANCH", "main")
        )

    # =====================================================
    # GITHUB CONNECTION
    # =====================================================

    def _connect(self):

        from github_sync import GitHubSync

        print(
            "Project Zero: Connecting to GitHub..."
        )

        self.syncer = GitHubSync()

        self.credentials_signature = (
            self._get_credentials_signature()
        )

    # =====================================================
    # SYNCHRONIZATION
    # =====================================================

    def _perform_sync(self):

        if not self._credentials_available():

            self.syncer = None
            self.credentials_signature = None

            self._set_status("disabled")

            if not self.missing_credentials_reported:

                print(
                    "Project Zero: GitHub sync is disabled. "
                    "Configure GitHub credentials to enable it."
                )

                self.missing_credentials_reported = True

            return

        self.missing_credentials_reported = False

        current_signature = self._get_credentials_signature()

        # Reconnect if credentials or repository settings changed.
        if (
            self.syncer is None
            or self.credentials_signature != current_signature
        ):

            self.syncer = None
            self._connect()

        self._set_status("syncing")

        print(
            "Project Zero: Syncing games with GitHub..."
        )

        self.syncer.sync_once()

        with self.status_lock:

            self.status = "successful"
            self.last_sync = datetime.now(
                timezone.utc
            ).isoformat()

            self.last_error = None

        print(
            "Project Zero: GitHub sync finished."
        )

    # =====================================================
    # BACKGROUND WORKER
    # =====================================================

    def _run(self):

        while not self.stop_event.is_set():

            self.wake_event.wait(self.retry_interval)
            self.wake_event.clear()

            if self.stop_event.is_set():
                break

            try:

                self._perform_sync()

            except Exception as error:

                self.syncer = None

                self._set_status(
                    "failed",
                    error=error
                )

                print(
                    f"Project Zero: GitHub sync failed: {error}"
                )

        self._set_status("stopped")


# =========================================================
# COMMAND LINE INFORMATION
# =========================================================

if __name__ == "__main__":

    service = SyncService()

    print("Project Zero GitHub Sync Service")
    print("Version: 0.4")

    print("\nGitHub credentials:")

    if service._credentials_available():
        print("Configured")
    else:
        print("Not configured")

    print("\nThe service is designed to run in the background.")
    print("Start it through the Project Zero application.")

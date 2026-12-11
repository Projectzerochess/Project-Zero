
"""
Project Zero - Automatic GitHub Sync Service
Version: 0.1

Runs game syncing in the background.
Can be triggered immediately after a game is saved.
Also retries periodically if syncing fails.
"""

import threading
import time

from github_sync import GitHubSync, GitHubSyncError


class SyncService:
    def __init__(self, retry_interval=300):
        self.retry_interval = retry_interval
        self.syncer = GitHubSync()

        self.wake_event = threading.Event()
        self.stop_event = threading.Event()
        self.worker_thread = None

    def start(self):
        """Start the background sync service."""
        if self.worker_thread and self.worker_thread.is_alive():
            return

        self.stop_event.clear()
        self.worker_thread = threading.Thread(
            target=self._run,
            daemon=True
        )
        self.worker_thread.start()

        # Perform an initial sync.
        self.trigger()

    def trigger(self):
        """Request a sync as soon as possible."""
        self.wake_event.set()

    def stop(self):
        """Stop the background service."""
        self.stop_event.set()
        self.wake_event.set()

        if self.worker_thread and self.worker_thread.is_alive():
            self.worker_thread.join(timeout=5)

    def _run(self):
        """Background worker."""
        while not self.stop_event.is_set():
            self.wake_event.wait(self.retry_interval)
            self.wake_event.clear()

            if self.stop_event.is_set():
                break

            try:
                print("Project Zero: Syncing games with GitHub...")
                self.syncer.sync_once()
                print("Project Zero: GitHub sync finished.")

            except GitHubSyncError as error:
                print(f"Project Zero: GitHub sync failed: {error}")

            except Exception as error:
                print(f"Project Zero: Unexpected sync error: {error}")

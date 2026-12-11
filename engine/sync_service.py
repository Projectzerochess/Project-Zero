
import threading

from github_sync import GitHubSync, GitHubSyncError


class SyncService:

    def __init__(self, retry_interval=300):
        self.retry_interval = retry_interval

        self.wake_event = threading.Event()
        self.stop_event = threading.Event()

        self.worker_thread = None
        self.syncer = None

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
        self.wake_event.set()

    def stop(self):
        self.stop_event.set()
        self.wake_event.set()

        if (
            self.worker_thread is not None
            and self.worker_thread.is_alive()
        ):
            self.worker_thread.join(timeout=5)

    def _run(self):

        while not self.stop_event.is_set():

            self.wake_event.wait(self.retry_interval)
            self.wake_event.clear()

            if self.stop_event.is_set():
                break

            try:
                print(
                    "Project Zero: Connecting to GitHub..."
                )

                # Create the GitHub connection only when syncing.
                # This prevents missing credentials from stopping
                # the chess GUI from opening.
                if self.syncer is None:
                    self.syncer = GitHubSync()

                print(
                    "Project Zero: Syncing games with GitHub..."
                )

                self.syncer.sync_once()

                print(
                    "Project Zero: GitHub sync finished."
                )

            except GitHubSyncError as error:
                self.syncer = None
                print(
                    f"Project Zero: GitHub sync failed: {error}"
                )

            except Exception as error:
                self.syncer = None
                print(
                    f"Project Zero: Unexpected sync error: {error}"
                )

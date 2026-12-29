"""One-shot release shared by mounted backends."""
class WriteRelease:
    """Cancellation wins until the final gate enters the commit phase."""

    def __init__(self):
        from threading import Lock
        self.lock = Lock()
        self.started = self.canceled = False

    def cancel(self, _rpc_id):
        with self.lock:
            if self.started:
                return False
            self.canceled = True
            return True

    def begin(self):
        with self.lock:
            if self.canceled or self.started:
                raise PermissionError("KOGNOS-CANCELED")
            self.started = True

"""Collect a bounded history of graph-attempt memory use on Apple Silicon."""

from threading import Event, Thread


class MPSMemorySampler:
    """Keep only maxima. These are lower bounds and require no GPU synchronization."""

    interval_seconds = 0.05

    def __init__(self, runtime):
        self.runtime = runtime
        self.stop_event = Event()
        self.samples = 0
        self.max_allocated = 0
        self.max_driver = 0
        self.error = None
        self.worker = Thread(target=self._poll, name="modiff-mps-memory", daemon=True)

    def _sample(self):
        try:
            allocated = int(self.runtime.current_allocated_memory())
            driver = int(self.runtime.driver_allocated_memory())
        except Exception as exc:
            self.error = str(exc) or type(exc).__name__
            return
        self.samples += 1
        self.max_allocated = max(self.max_allocated, allocated)
        self.max_driver = max(self.max_driver, driver)

    def _poll(self):
        while not self.stop_event.wait(self.interval_seconds):
            self._sample()
            if self.error is not None:
                break

    def start(self):
        self._sample()
        if self.error is None:
            self.worker.start()

    def finish(self):
        self.stop_event.set()
        if self.worker.ident is not None:
            self.worker.join(timeout=1)
            if self.worker.is_alive():
                return {"memorySampleError": "MPS memory sampler did not finish in time."}
        if self.error is None:
            self._sample()
        if self.error is not None:
            return {"memorySampleError": self.error}
        return {
            "memoryPeakMethod": "mps-periodic-samples-v1",
            "memorySampleIntervalMs": round(self.interval_seconds * 1000),
            "memorySampleCount": self.samples,
            "sampledPeakAllocatedBytes": self.max_allocated,
            "sampledPeakDriverAllocatedBytes": self.max_driver,
        }

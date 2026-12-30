"""Replacements for the judge's own parts."""
from kernel_judge import ClockMonitor, Compiler, CompileResult, JobQueue
from kernel_judge.storage.sqlite import SqliteStore


class Lifo(JobQueue):
    def __init__(self):
        self.jobs = []

    def put(self, job_id, job):
        self.jobs.insert(0, job_id)

    def next(self):
        return self.jobs.pop(0) if self.jobs else None

    def waiting(self):
        return list(self.jobs)


class TempStore(SqliteStore):
    pass


class FakeCompiler(Compiler):
    def compile(self, source, kernel_names, options):
        return CompileResult(ok=False, error="fake compiler")


class NoClocks(ClockMonitor):
    def start(self):
        pass

    def stop(self):
        pass

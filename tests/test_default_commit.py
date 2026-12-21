from euclidean.search.methods import ExactPg, TsRankPg


class FakeEngine:
    def __init__(self):
        self.commits = []

    def exact(self, spec, template, commit, query, k):
        self.commits.append(commit)
        return []

    def ts_rank(self, variant, template, commit, text, tokens, k):
        self.commits.append(commit)
        return []


class FakeSpec:
    name = "m"


class FakeCache:
    spec = FakeSpec()
    template = "header-v1"

    def query_vector(self, query):
        return None


class Case:
    id = "c"
    query = "q"
    base_commit = None


def test_pg_methods_fall_back_to_the_dataset_commit():
    engine = FakeEngine()
    ExactPg(FakeCache(), engine, 10, "d" * 40).rank(Case(), [])
    TsRankPg(engine, "split", 10, "d" * 40).rank(Case(), [])
    assert engine.commits == ["d" * 40, "d" * 40]

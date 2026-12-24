# pyre-check: gate=1
import _warnings
import os
import sys
import warnings


expected = [
    ("default", None, DeprecationWarning, "__main__", 0),
    ("ignore", None, DeprecationWarning, None, 0),
    ("ignore", None, PendingDeprecationWarning, None, 0),
    ("ignore", None, ImportWarning, None, 0),
    ("ignore", None, ResourceWarning, None, 0),
]
assert _warnings.filters == expected
assert _warnings._onceregistry == {}
assert _warnings._defaultaction == "default"

with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    source = []
    _warnings.warn("native warning", UserWarning, source=source)
    warning = caught[-1]
    assert str(warning.message) == "native warning"
    assert warning.category is UserWarning
    assert warning.filename == __file__
    assert warning.source is source
    assert warning.line is None

with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    source = []
    _warnings.warn("positional source", UserWarning, 1, source)
    assert caught[-1].source is source

try:
    _warnings.warn("too many", UserWarning, 1, None, ())
except TypeError:
    pass
else:
    raise AssertionError("positional skip_file_prefixes accepted")

with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("ignore", UserWarning)
    registry = {}
    _warnings.warn_explicit(
        "ignored", UserWarning, "<warnings-test>", 44, registry=registry
    )
    assert caught == []
    assert list(registry) == ["version"]

with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("once")
    registry = {}
    for _ in range(3):
        _warnings.warn_explicit(
            "only once", UserWarning, "<warnings-test>", 12, registry=registry
        )
    assert len(caught) == 1

with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("all")
    _warnings.warn_explicit("all alias", UserWarning, "<warnings-test>", 1)
    _warnings.warn_explicit("all alias", UserWarning, "<warnings-test>", 1)
    assert len(caught) == 2

try:
    _warnings.warn("bad category", 123)
except TypeError:
    pass
else:
    raise AssertionError("non-Warning category accepted")

try:
    _warnings.warn("bad prefixes", skip_file_prefixes=[])
except TypeError:
    pass
else:
    raise AssertionError("non-tuple skip_file_prefixes accepted")

try:
    _warnings.warn("bad prefix item", skip_file_prefixes=(1,))
except TypeError:
    pass
else:
    raise AssertionError("non-str skip_file_prefixes item accepted")


def warning_from_skipped_helper():
    _warnings.warn(
        "skip helper",
        skip_file_prefixes=(os.path.dirname(__file__),),
    )


with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    warning_from_skipped_helper()
    assert caught[-1].filename != __file__

for kwargs in ({"module_globals": True}, {"registry": 42}):
    try:
        _warnings.warn_explicit("bad mapping", UserWarning, "filename", 1, **kwargs)
    except (TypeError, AttributeError):
        pass
    else:
        raise AssertionError("invalid warning mapping accepted")


class Loader:
    def get_source(self, fullname):
        assert fullname == "warnings_source_test"
        return "first line\nsecond line\n"


class Spec:
    def __init__(self, loader):
        self.loader = loader


with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    _warnings.warn_explicit(
        "loader source",
        UserWarning,
        "loader.py",
        2,
        module_globals={
            "__spec__": Spec(Loader()),
            "__name__": "warnings_source_test",
        },
    )
    assert len(caught) == 1
    # `WarningMessage.line` is not asserted here or below: 3.15.0 leaves it
    # None, and later 3.15 builds pass the line that the loader returned.

# module_globals is read through __spec__.loader; naming the loader only as
# __loader__, or disagreeing with __spec__.loader, is deprecated and warns
# before the source lookup runs.
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    _warnings.warn_explicit(
        "loader source",
        UserWarning,
        "loader.py",
        2,
        module_globals={"__loader__": Loader(), "__name__": "warnings_source_test"},
    )
    assert [entry.category for entry in caught] == [DeprecationWarning, UserWarning]
    assert str(caught[0].message) == "Module globals is missing a __spec__.loader"

with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    _warnings.warn_explicit(
        "loader source",
        UserWarning,
        "loader.py",
        2,
        module_globals={
            "__spec__": Spec(Loader()),
            "__loader__": Loader(),
            "__name__": "warnings_source_test",
        },
    )
    assert [entry.category for entry in caught] == [DeprecationWarning, UserWarning]
    assert str(caught[0].message) == "Module globals; __loader__ != __spec__.loader"


class BadLoader:
    def get_source(self, fullname):
        class BadSource(str):
            def splitlines(self):
                return 42

        return BadSource("source")


with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    _warnings.warn_explicit(
        "bad loader source",
        UserWarning,
        "loader.py",
        1,
        module_globals={"__spec__": Spec(BadLoader()), "__name__": "bad_source"},
    )
    assert len(caught) == 1

print("stdlib warnings ok", sys.version_info[:2])

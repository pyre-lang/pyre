# pyre-check: selfcheck
# pyre-check: selfcheck-compiles=views
# Each dict view keeps its own type when a compiled loop allocates it.
# `dict_values` has no set operators, and `reversed()` picks the iterator by
# the view's type.


def views(n):
    for i in range(n):
        d = {"a": i, "b": i * 2}
        assert type(d.keys()).__name__ == "dict_keys", i
        assert type(d.values()).__name__ == "dict_values", i
        assert type(d.items()).__name__ == "dict_items", i
        assert list(reversed(d.keys())) == ["b", "a"], i
        assert list(reversed(d.values())) == [i * 2, i], i
        assert list(reversed(d.items())) == [("b", i * 2), ("a", i)], i
        assert list(d.values()) == [i, i * 2], i
        try:
            d.values() | {1}
        except TypeError:
            pass
        else:
            raise AssertionError(i)
        assert d.keys() | {"c"} == {"a", "b", "c"}, i


views(6000)
print("PASS")

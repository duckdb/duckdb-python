import datetime
import gc
import sys
import warnings
import weakref

import pytest
from conftest import ENGINE_GE_2_1

import duckdb
from duckdb.sqltypes import (
    BIGINT,
    BIT,
    BLOB,
    BOOLEAN,
    DATE,
    DOUBLE,
    FLOAT,
    HUGEINT,
    INTEGER,
    INTERVAL,
    SMALLINT,
    SQLNULL,
    TIME,
    TIME_TZ,
    TIMESTAMP,
    TIMESTAMP_MS,
    TIMESTAMP_NS,
    TIMESTAMP_S,
    TIMESTAMP_TZ,
    TINYINT,
    UBIGINT,
    UHUGEINT,
    UINTEGER,
    USMALLINT,
    UTINYINT,
    UUID,
    VARCHAR,
    DuckDBPyType,
)


class TestType:
    def test_sqltype(self):
        assert str(duckdb.sqltype("struct(a VARCHAR, b BIGINT)")) == "STRUCT(a VARCHAR, b BIGINT)"
        # TODO: add tests with invalid type_str  # noqa: TD002, TD003

    def test_primitive_types(self):
        assert str(SQLNULL) == '"NULL"'
        assert str(BOOLEAN) == "BOOLEAN"
        assert str(TINYINT) == "TINYINT"
        assert str(UTINYINT) == "UTINYINT"
        assert str(SMALLINT) == "SMALLINT"
        assert str(USMALLINT) == "USMALLINT"
        assert str(INTEGER) == "INTEGER"
        assert str(UINTEGER) == "UINTEGER"
        assert str(BIGINT) == "BIGINT"
        assert str(UBIGINT) == "UBIGINT"
        assert str(HUGEINT) == "HUGEINT"
        assert str(UHUGEINT) == "UHUGEINT"
        assert str(UUID) == "UUID"
        assert str(FLOAT) == "FLOAT"
        assert str(DOUBLE) == "DOUBLE"
        assert str(DATE) == "DATE"
        assert str(TIMESTAMP) == "TIMESTAMP"
        assert str(TIMESTAMP_MS) == "TIMESTAMP_MS"
        assert str(TIMESTAMP_NS) == "TIMESTAMP_NS"
        assert str(TIMESTAMP_S) == "TIMESTAMP_S"
        assert str(TIME) == "TIME"
        assert str(TIME_TZ) == "TIME WITH TIME ZONE"
        assert str(TIMESTAMP_TZ) == "TIMESTAMP WITH TIME ZONE"
        assert str(VARCHAR) == "VARCHAR"
        assert str(BLOB) == "BLOB"
        assert str(BIT) == "BIT"
        assert str(INTERVAL) == "INTERVAL"

    def test_list_type(self):
        type = duckdb.list_type(BIGINT)
        assert str(type) == "BIGINT[]"

    def test_array_type(self):
        type = duckdb.array_type(BIGINT, 3)
        assert str(type) == "BIGINT[3]"

    def test_struct_type(self):
        type = duckdb.struct_type({"a": BIGINT, "b": BOOLEAN})
        assert str(type) == "STRUCT(a BIGINT, b BOOLEAN)"

        # TODO: create an unnamed struct when fields are provided as a list  # noqa: TD002, TD003
        type = duckdb.struct_type([BIGINT, BOOLEAN])
        assert str(type) == "STRUCT(v1 BIGINT, v2 BOOLEAN)"

    @pytest.mark.parametrize("fields", [{}, []])
    def test_empty_struct_type(self, fields):
        type = duckdb.struct_type(fields)
        assert type == duckdb.sql("select {} as s").types[0]
        assert duckdb.execute("select ?", [duckdb.Value({}, type)]).fetchall() == [({},)]
        assert duckdb.sql(f"select {{}}::{type}").fetchall() == [({},)]

    def test_incomplete_struct_type(self):
        with pytest.raises(
            duckdb.InvalidInputException, match="Could not convert empty dictionary to a duckdb STRUCT type"
        ):
            DuckDBPyType({})

    def test_map_type(self):
        type = duckdb.map_type(duckdb.sqltype("BIGINT"), duckdb.sqltype("DECIMAL(10, 2)"))
        assert str(type) == "MAP(BIGINT, DECIMAL(10,2))"

    def test_decimal_type(self):
        type = duckdb.decimal_type(5, 3)
        assert str(type) == "DECIMAL(5,3)"

    def test_string_type(self):
        type = duckdb.string_type()
        assert str(type) == "VARCHAR"

    def test_string_type_collation(self):
        type = duckdb.string_type("NOCASE")
        assert str(type) == ("VARCHAR('NOCASE')" if ENGINE_GE_2_1 else "VARCHAR")

    def test_union_type(self):
        type = duckdb.union_type([BIGINT, VARCHAR, TINYINT])
        assert str(type) == "UNION(v1 BIGINT, v2 VARCHAR, v3 TINYINT)"

        type = duckdb.union_type({"a": BIGINT, "b": VARCHAR, "c": TINYINT})
        assert str(type) == "UNION(a BIGINT, b VARCHAR, c TINYINT)"

    @pytest.mark.skipif(sys.version_info < (3, 9), reason="requires >= python3.9")
    def test_implicit_convert_from_builtin_type(self):
        type = duckdb.list_type(list[str])
        assert str(type.child) == "VARCHAR[]"

        mapping = {str: "VARCHAR", int: "BIGINT", bytes: "BLOB", bytearray: "BLOB", bool: "BOOLEAN", float: "DOUBLE"}
        for duckdb_type, expected in mapping.items():
            res = duckdb.list_type(duckdb_type)
            assert str(res.child) == expected

        res = duckdb.list_type({"a": str, "b": int})
        assert str(res.child) == "STRUCT(a VARCHAR, b BIGINT)"

        res = duckdb.list_type(dict[str, int])
        assert str(res.child) == "MAP(VARCHAR, BIGINT)"

        res = duckdb.list_type(list[str])
        assert str(res.child) == "VARCHAR[]"

        res = duckdb.list_type(list[dict[str, dict[list[str], str]]])
        assert str(res.child) == "MAP(VARCHAR, MAP(VARCHAR[], VARCHAR))[]"

        res = duckdb.list_type(list[str | int])
        assert str(res.child) == "UNION(u1 VARCHAR, u2 BIGINT)[]"

    def test_implicit_convert_from_numpy(self, duckdb_cursor):
        np = pytest.importorskip("numpy")

        type_mapping = {
            "bool": "BOOLEAN",
            "int8": "TINYINT",
            "uint8": "UTINYINT",
            "int16": "SMALLINT",
            "uint16": "USMALLINT",
            "int32": "INTEGER",
            "uint32": "UINTEGER",
            "int64": "BIGINT",
            "uint64": "UBIGINT",
            "float16": "FLOAT",
            "float32": "FLOAT",
            "float64": "DOUBLE",
        }

        builtins = []
        builtins += [np.bool_]
        builtins += [np.byte]
        builtins += [np.ubyte]
        builtins += [np.short]
        builtins += [np.ushort]
        builtins += [np.intc]
        builtins += [np.uintc]
        builtins += [np.int_]
        builtins += [np.uint]
        builtins += [np.longlong]
        builtins += [np.ulonglong]
        builtins += [np.half]
        builtins += [np.float16]
        builtins += [np.single]
        builtins += [np.double]

        for builtin in builtins:
            print(builtin)
            type = duckdb_cursor.list_type(builtin)
            dtype_str = str(builtin().dtype)
            duckdb_type_str = str(type.child)
            assert type_mapping[dtype_str] == duckdb_type_str

    def test_attribute_accessor(self):
        type = duckdb.row_type([BIGINT, duckdb.list_type(duckdb.map_type(BLOB, BIT))])
        assert not hasattr(type, "a")
        assert hasattr(type, "v1")

        field_one = type["v1"]
        assert str(field_one) == "BIGINT"
        field_one = type.v1
        assert str(field_one) == "BIGINT"

        field_two = type["v2"]
        assert str(field_two) == "MAP(BLOB, BIT)[]"

        child_type = type.v2.child
        assert str(child_type) == "MAP(BLOB, BIT)"

    def test_json_type(self):
        json_type = duckdb.type("JSON")

        val = duckdb.Value('{"duck": 42}', json_type)
        res = duckdb.execute("select typeof($1)", [val]).fetchone()
        assert res == ("JSON",)

    def test_struct_from_dict(self):
        res = duckdb.list_type({"a": VARCHAR, "b": VARCHAR})
        assert res == "STRUCT(a VARCHAR, b VARCHAR)[]"

    def test_hash_method(self):
        type1 = duckdb.list_type({"a": VARCHAR, "b": VARCHAR})
        type2 = duckdb.list_type({"b": VARCHAR, "a": VARCHAR})
        type3 = VARCHAR

        type_set = set()
        type_set.add(type1)
        type_set.add(type2)
        type_set.add(type3)

        type_set.add(type1)
        expected = ["STRUCT(a VARCHAR, b VARCHAR)[]", "STRUCT(b VARCHAR, a VARCHAR)[]", "VARCHAR"]
        assert sorted([str(x) for x in list(type_set)]) == expected

    # NOTE: we can support this, but I don't think going through hoops for an outdated version of python is worth it
    @pytest.mark.skipif(sys.version_info < (3, 9), reason="python3.7 does not store Optional[..] in a recognized way")
    def test_optional(self):
        type = DuckDBPyType(str | None)
        assert type == "VARCHAR"
        type = DuckDBPyType(int | bool | None)
        assert type == "UNION(u1 BIGINT, u2 BOOLEAN)"
        type = DuckDBPyType(list[int] | None)
        assert type == "BIGINT[]"
        type = DuckDBPyType(dict[int, str] | None)
        assert type == "MAP(BIGINT, VARCHAR)"
        type = DuckDBPyType(dict[int | None, str | None] | None)
        assert type == "MAP(BIGINT, VARCHAR)"
        type = DuckDBPyType(dict[int | None, str | None] | None)
        assert type == "MAP(BIGINT, VARCHAR)"
        type = DuckDBPyType(str | None | bool)
        assert type == "UNION(u1 VARCHAR, u2 BOOLEAN)"
        type = DuckDBPyType(str | None)
        assert type == "VARCHAR"

    @pytest.mark.skipif(sys.version_info < (3, 10), reason="'str | None' syntax requires Python 3.10 or higher")
    def test_optional_310(self):
        type = DuckDBPyType(str | None)
        assert type == "VARCHAR"

    def test_children_attribute(self):
        assert DuckDBPyType("INTEGER[]").children == [("child", DuckDBPyType("INTEGER"))]
        assert DuckDBPyType("INTEGER[2]").children == [("child", DuckDBPyType("INTEGER")), ("size", 2)]
        assert DuckDBPyType("INTEGER[2][3]").children == [("child", DuckDBPyType("INTEGER[2]")), ("size", 3)]
        assert DuckDBPyType("ENUM('a', 'b', 'c')").children == [("values", ["a", "b", "c"])]

    def test_the_members_of_a_tuple_have_empty_names(self):
        integer, text = DuckDBPyType("INTEGER"), DuckDBPyType("VARCHAR")
        assert DuckDBPyType("STRUCT(a INTEGER, b VARCHAR)").children == [("a", integer), ("b", text)]
        assert DuckDBPyType("TUPLE(INTEGER, VARCHAR)").children == [("", integer), ("", text)]
        tuple_type, struct_type = duckdb.sql("SELECT (1, 'x') AS t, {'': 1} AS s").types
        assert (tuple_type.id, struct_type.id) == ("tuple", "struct")
        assert tuple_type.children == [("", integer), ("", text)]
        assert struct_type.children == [("", integer)]
        assert DuckDBPyType("TUPLE(INTEGER, VARCHAR)[]").children[0][1].children == [("", integer), ("", text)]


CONSTRUCTED = []


class Interrupting:
    def __init__(self) -> None:
        CONSTRUCTED.append(type(self).__name__)
        raise KeyboardInterrupt


class Failing:
    def __init__(self) -> None:
        CONSTRUCTED.append(type(self).__name__)
        msg = "raised by the constructor"
        raise RuntimeError(msg)


class Plain:
    def __init__(self) -> None:
        CONSTRUCTED.append(type(self).__name__)


class WithADtype:
    """An instance would carry a dtype as a numpy scalar does, which is no reason to read the class as one."""

    dtype = "int32"

    def __init__(self) -> None:
        CONSTRUCTED.append(type(self).__name__)


class RaisingName:
    """A dict key whose str() raises, so converting a dict that holds it runs code that raises."""

    def __init__(self, error: type[BaseException]) -> None:
        self.error = error

    def __str__(self) -> str:
        raise self.error


def annotated(annotation):
    """A function whose one parameter carries the annotation, for create_function to convert."""

    def identity(x):
        return x

    identity.__annotations__ = {"x": annotation}
    return identity


def outcome(call):
    """What a call returned or raised, so an interrupt that escapes fails the test instead of ending the session."""
    try:
        return call()
    except BaseException as error:
        return error


UNKNOWN_CLASSES = [Interrupting, Failing, Plain, WithADtype]


class TestAClassThatIsNoType:
    """A class that is neither a builtin the conversion knows nor a numpy scalar type is refused without a call."""

    @pytest.mark.parametrize("cls", UNKNOWN_CLASSES)
    @pytest.mark.parametrize(
        ("compare", "expected"),
        [
            pytest.param(lambda cls: INTEGER == cls, False, id="eq"),  # noqa: SIM300
            pytest.param(lambda cls: INTEGER != cls, True, id="ne"),  # noqa: SIM300
            pytest.param(lambda cls: INTEGER == {"a": cls}, False, id="eq_struct_field"),  # noqa: SIM300
        ],
    )
    def test_comparing_with_it_does_not_call_it(self, cls, compare, expected):
        CONSTRUCTED.clear()
        assert outcome(lambda: compare(cls)) is expected
        assert CONSTRUCTED == []

    @pytest.mark.parametrize("cls", UNKNOWN_CLASSES)
    @pytest.mark.parametrize(
        ("convert", "error"),
        [
            pytest.param(lambda con, cls: DuckDBPyType(cls), TypeError, id="constructor"),
            pytest.param(lambda con, cls: con.list_type(cls), TypeError, id="list_type"),
            pytest.param(lambda con, cls: con.struct_type({"a": cls}), duckdb.InvalidInputException, id="struct_type"),
            pytest.param(
                lambda con, cls: con.execute("SELECT ?", [duckdb.Value(1, cls)]),
                duckdb.InvalidInputException,
                id="value_type",
            ),
            pytest.param(
                lambda con, cls: con.create_function("f", lambda x: x, [cls], BIGINT), TypeError, id="udf_parameter"
            ),
        ],
    )
    def test_converting_it_is_refused_without_calling_it(self, cls, convert, error):
        con = duckdb.connect()
        CONSTRUCTED.clear()
        assert isinstance(outcome(lambda: convert(con, cls)), error)
        assert CONSTRUCTED == []

    def test_a_class_whose_constructor_needs_arguments_gets_the_conversion_s_refusal(self):
        with pytest.raises(TypeError, match="Could not convert from unknown 'type' to DuckDBPyType"):
            DuckDBPyType(datetime.date)

    def test_a_numpy_scalar_type_still_converts(self):
        np = pytest.importorskip("numpy")

        class Subclassed(np.int32):
            pass

        assert DuckDBPyType(np.int32) == INTEGER
        assert DuckDBPyType(Subclassed) == INTEGER
        assert INTEGER == np.int32  # noqa: SIM300
        assert INTEGER != np.int64  # noqa: SIM300

    @pytest.mark.parametrize(
        ("name", "subclassed"),
        [
            pytest.param("str_", False, id="str_"),
            pytest.param("object_", False, id="object_"),
            pytest.param("datetime64", False, id="datetime64"),
            pytest.param("void", False, id="void"),
            pytest.param("generic", False, id="generic"),
            pytest.param("integer", False, id="integer"),
            pytest.param("integer", True, id="subclass_of_integer"),
            pytest.param("generic", True, id="subclass_of_generic"),
        ],
    )
    def test_a_numpy_scalar_type_without_a_duckdb_type_is_refused(self, name, subclassed):
        np = pytest.importorskip("numpy")
        scalar = getattr(np, name)
        if subclassed:
            scalar = type(f"SubclassOf{name}", (scalar,), {})
        # Warnings are recorded, not raised, so a numpy that converts these with a warning (1.x) fails on either.
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            with pytest.raises(TypeError, match="Could not convert from unknown 'type' to DuckDBPyType"):
                DuckDBPyType(scalar)
        assert [str(warning.message) for warning in caught] == []


class TestKeptNumpyScalarTypes:
    """numpy's own scalar classes are converted once and kept; a subclass of one is converted each time and not kept."""

    @pytest.mark.parametrize(("name", "expected"), [("int32", INTEGER), ("intc", INTEGER), ("longlong", BIGINT)])
    def test_a_kept_class_converts_the_same_again(self, name, expected):
        np = pytest.importorskip("numpy")
        scalar = getattr(np, name)
        assert [DuckDBPyType(scalar) for _ in range(3)] == [expected] * 3
        assert expected == scalar
        assert expected == scalar

    def test_a_converted_subclass_can_be_collected(self):
        np = pytest.importorskip("numpy")
        enabled = gc.isenabled()
        gc.disable()
        try:
            subclassed = type("Collectable", (np.int16,), {})
            assert DuckDBPyType(subclassed) == SMALLINT
            assert SMALLINT == subclassed  # noqa: SIM300
            alive = weakref.ref(subclassed)
            del subclassed
            gc.collect()
            assert alive() is None
        finally:
            if enabled:
                gc.enable()


class TestConvertingATypeOperand:
    """Converting an operand to a type refuses on an Exception and lets every other BaseException through."""

    @pytest.mark.parametrize("error", [KeyboardInterrupt, SystemExit])
    @pytest.mark.parametrize(
        "convert",
        [
            pytest.param(lambda con, fields: INTEGER == fields, id="eq"),  # noqa: SIM300
            pytest.param(lambda con, fields: INTEGER != fields, id="ne"),  # noqa: SIM300
            pytest.param(lambda con, fields: con.struct_type({"a": fields}), id="struct_type_field"),
            pytest.param(lambda con, fields: con.execute("SELECT ?", [duckdb.Value(1, fields)]), id="value_type"),
            pytest.param(lambda con, fields: con.create_function("f", annotated(fields)), id="udf_annotation"),
        ],
    )
    def test_an_interrupt_reaches_the_caller(self, convert, error):
        con = duckdb.connect()
        with pytest.raises(error):
            convert(con, {RaisingName(error): int})
        assert con.execute("SELECT 42").fetchone() == (42,)

    def test_an_exception_makes_the_comparison_false(self):
        fields = {RaisingName(RuntimeError): int}
        assert (INTEGER == fields) is False  # noqa: SIM300
        assert (INTEGER != fields) is True  # noqa: SIM300

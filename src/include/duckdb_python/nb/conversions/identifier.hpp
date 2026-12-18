#pragma once
#include "duckdb_python/nb/casters.hpp"
#include "duckdb/common/identifier.hpp"

namespace nanobind {
namespace detail {
template <>
struct type_caster<duckdb::Identifier> {
	NB_TYPE_CASTER(duckdb::Identifier, const_name("str"))

	// Python str -> Identifier
	bool from_python(handle src, uint8_t, cleanup_list *) noexcept {
		if (!PyUnicode_Check(src.ptr())) {
			return false;
		}
		try {
			value = duckdb::Identifier(nanobind::cast<std::string>(src));
		} catch (...) {
			return false;
		}
		return true;
	}

	// Identifier -> Python str; an unset one, such as the name of a TUPLE member, is the empty string, because
	// GetIdentifierName throws for it and an exception here ends the process.
	static handle from_cpp(const duckdb::Identifier &id, rv_policy, cleanup_list *) noexcept {
		return PyUnicode_FromStringAndSize(id.c_str(), (Py_ssize_t)id.size());
	}
};
} // namespace detail
} // namespace nanobind

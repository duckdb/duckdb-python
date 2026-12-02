//===----------------------------------------------------------------------===//
//                         DuckDB
//
// duckdb_python/jupyter_progress_bar_display.hpp
//
//
//===----------------------------------------------------------------------===//

#pragma once

#include "duckdb_python/registered_py_object.hpp"
#include "duckdb/common/progress_bar/progress_bar_display.hpp"
#include "duckdb/common/helper.hpp"

namespace duckdb {

class JupyterProgressBarDisplay : public ProgressBarDisplay {
public:
	JupyterProgressBarDisplay();
	virtual ~JupyterProgressBarDisplay() {
	}

	static unique_ptr<ProgressBarDisplay> Create();

public:
	void Update(double progress);
	void Finish();

private:
	void Initialize();

private:
	//! The engine destroys the display at the end of a statement, on a thread that may not hold the GIL
	unique_ptr<PyObjectHolder> progress_bar;
};

} // namespace duckdb

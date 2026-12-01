#include "duckdb_python/engine/result.hpp"
#include "duckdb_python/engine/connection.hpp"
#include "duckdb_python/pyutil.hpp"

#include "duckdb/common/arrow/arrow_converter.hpp"
#include "duckdb/common/arrow/nanoarrow/nanoarrow.hpp"
#include "duckdb/common/enums/query_result_state.hpp"
#include "duckdb/common/unordered_map.hpp"
#include "duckdb/common/unordered_set.hpp"
#include "duckdb/main/client_context.hpp"
#include "duckdb/main/database.hpp"

#include <chrono>
#include <thread>

namespace duckdb {
namespace engine {

namespace {

struct LiveResults {
	mutex lock;
	unordered_set<Result *> results;
};

//! Never destroyed: results are still freed while the process exits
LiveResults *live_results = new LiveResults(); // NOLINT: allow global

LiveResults &GetLiveResults() {
	return *live_results;
}

} // namespace

void Result::AfterForkInChild() {
	// Leaked: its lock may be held by a thread the child does not have
	live_results = new LiveResults(); // NOLINT: allow global
}

Format::Format(shared_ptr<ResultFormat> engine_format_p) : engine_format(std::move(engine_format_p)) {
}

Format Format::Chunks() {
	return Format(nullptr);
}

Format Format::Arrow(idx_t batch_size) {
	if (batch_size == 0) {
		throw InvalidInputException("The Arrow batch size must be larger than 0");
	}
	return Format(make_shared_ptr<ArrowFormat>(batch_size));
}

//! Runs tasks until the query ends or, when asked, until the engine waits for the consumer
static QueryResultState Drive(QueryResult &result, const InterruptCheck &check, bool stop_when_ready) {
	// A result that arrives finished has no context to run tasks on; Poll reports that without touching it.
	auto state = result.Poll();
	while (!IsTerminal(state) && !(stop_when_ready && state == QueryResultState::READY)) {
		check();
		if (state == QueryResultState::BLOCKED || state == QueryResultState::READY ||
		    state == QueryResultState::NO_TASKS_AVAILABLE) {
			result.WaitForTask();
		}
		state = result.ExecuteTask();
	}
	return state;
}

void Complete(QueryResult &result, const InterruptCheck &check) {
	if (result.HasError()) {
		result.ThrowError();
	}
	result.Materialize();
	Drive(result, check, false);
	// FINISHED only means the executor is done: Complete takes the rows and ends the query with its
	// transaction step. Left open, the next statement would roll it back.
	result.Complete();
	if (result.HasError()) {
		result.ThrowError();
	}
}

Result::Result(unique_ptr<QueryResult> submitted, StatementType written_type, Format format_p)
    : handle(std::move(submitted)), format(std::move(format_p)), state(State::PENDING) {
	if (!handle) {
		throw InternalException("engine::Result created without a query result");
	}
	if (handle->HasError()) {
		handle->ThrowError();
	}
	completes_before_returning = !StreamsByDefault(written_type, *handle);
	client_properties = handle->client_properties;
	if (!client_properties.client_context) {
		throw InternalException("engine::Result created without a client context");
	}
	connection_state = ConnectionState::Get(*client_properties.client_context);
	context_owner = client_properties.client_context->shared_from_this();
	database_owner = client_properties.client_context->db;
	CaptureMetadata();
}

void Result::Register(const shared_ptr<Result> &result) {
	auto &live = GetLiveResults();
	lock_guard<mutex> guard(live.lock);
	live.results.insert(result.get());
}

void Result::CaptureMetadata() {
	if (metadata_available || !handle->MetadataAvailable()) {
		return;
	}
	names = handle->GetNames();
	types = handle->GetTypes();
	properties = handle->GetStatementProperties();
	if (format.IsArrow()) {
		auto &schema = handle->FormatState<ArrowFormat>().Schema();
		if (duckdb_nanoarrow::ArrowSchemaDeepCopy(&schema, &arrow_schema.arrow_schema) != NANOARROW_OK) {
			throw OutOfMemoryException("Failed to copy the Arrow schema of the query result");
		}
	}
	metadata_available = true;
}

void Result::RequireMetadata() const {
	if (!metadata_available) {
		throw InternalException("engine::Result metadata read before the statement that produces the result was bound");
	}
}

Result::~Result() {
	{
		auto &live = GetLiveResults();
		lock_guard<mutex> guard(live.lock);
		live.results.erase(this);
	}
	try {
		Close();
	} catch (...) { // NOLINT: a destructor must not throw
	}
}

vector<shared_ptr<Result>> Result::Live() {
	vector<shared_ptr<Result>> held;
	auto &live = GetLiveResults();
	lock_guard<mutex> guard(live.lock);
	held.reserve(live.results.size());
	for (auto result : live.results) {
		try {
			held.push_back(result->shared_from_this());
		} catch (std::bad_weak_ptr &) { // NOLINT: one whose last owner is destroying it has no owner left to share
		}
	}
	return held;
}

void Result::OpenStream() {
	// Such a statement cannot be streamed; its rows are served from the retained handle instead
	if (CompletesBeforeReturning()) {
		return;
	}
	lock_guard<mutex> guard(handle_lock);
	// A concurrent first consumer can have settled the result while this one waited for the lock
	if (state != State::PENDING || !handle) {
		return;
	}
	try {
		if (format.IsArrow()) {
			stream = make_uniq<QueryResultStream<ArrowFormat>>(std::move(handle));
		} else {
			stream = make_uniq<QueryResultStream<ChunkFormat>>(std::move(handle));
		}
	} catch (...) {
		// A stream that fails to open has consumed and ended the query
		state = State::CLOSED;
		throw;
	}
	state = State::STREAMING;
}

void Result::EndStream() {
	// The stream object stays alive: another thread can still be inside a fetch on it, and a drained
	// stream keeps reporting its terminal state
	state = State::DRAINED;
}

template <class FORMAT>
unique_ptr<typename FORMAT::T> Result::FetchStreamUnit(const InterruptCheck &check) {
	auto &typed = static_cast<QueryResultStream<FORMAT> &>(*stream);
	while (true) {
		unique_ptr<typename FORMAT::T> unit;
		auto query_state = typed.TryFetch(unit);
		if (unit) {
			return unit;
		}
		if (query_state == QueryResultState::FINISHED) {
			EndStream();
			return nullptr;
		}
		if (query_state == QueryResultState::EXECUTION_ERROR) {
			// An engine error ends the query, as on the other paths that drive it; its stream already closed itself
			try {
				typed.GetErrorObject().Throw();
			} catch (...) {
				CloseAfterFailure(std::current_exception());
				throw;
			}
		}
		check();
		query_state = typed.ExecuteTask();
		if (query_state == QueryResultState::BLOCKED || query_state == QueryResultState::NO_TASKS_AVAILABLE) {
			typed.WaitForTask();
		}
	}
}

shared_ptr<DatabaseInstance> Result::TryGetDatabase() const {
	return database_owner.lock();
}

shared_ptr<ClientContext> Result::TryGetContext() const {
	auto context = context_owner.lock();
	if (!context) {
		throw ConnectionException("Connection has already been closed");
	}
	return context;
}

void Result::CloseAfterFailure(std::exception_ptr error) noexcept {
	DUCKDB_PY_ASSERT_GIL_RELEASED();
	{
		lock_guard<mutex> guard(handle_lock);
		if (!failed) {
			failure = std::move(error);
			failed = true;
		}
	}
	// Called under the claim: ending a query can run Python code, such as a file's close, that reenters the
	// connection, and the claim makes it refuse instead of waiting on the call that holds the connection
	try {
		Close();
	} catch (...) { // NOLINT: the error of the failed call is the one to report
	}
}

void Result::CloseWithError(std::exception_ptr error) {
	// The claim makes Python code that the close runs refuse to reenter the connection, and a busy or closed
	// connection ends the query without it, as Close does
	unique_ptr<ConnectionClaim> claim;
	try {
		claim = ClaimWhileRunning();
	} catch (...) { // NOLINT
	}
	CloseAfterFailure(std::move(error));
}

void Result::ThrowIfFailed() const {
	if (failed) {
		std::rethrow_exception(failure);
	}
}

unique_ptr<ConnectionClaim> Result::ClaimWhileRunning() {
	// Rows already in the client need no engine work, so a fetch of them claims nothing and works anywhere
	if (state != State::PENDING && state != State::STREAMING) {
		return nullptr;
	}
	return make_uniq<ConnectionClaim>(*connection_state, *TryGetContext());
}

void Result::RetainClaimed(const InterruptCheck &check) {
	DUCKDB_PY_ASSERT_GIL_RELEASED();
	if (state != State::PENDING) {
		return;
	}
	D_ASSERT(connection_state->Claimed());
	try {
		Complete(*handle, check);
		CaptureMetadata();
	} catch (...) {
		CloseAfterFailure(std::current_exception());
		throw;
	}
	state = State::RETAINED;
}

void Result::SettleClaimed(const InterruptCheck &check) {
	DUCKDB_PY_ASSERT_GIL_RELEASED();
	if (state != State::PENDING) {
		return;
	}
	D_ASSERT(connection_state->Claimed());
	if (CompletesBeforeReturning()) {
		RetainClaimed(check);
		return;
	}
	try {
		// Undecided, the engine parks the first unit at the result sink; READY means it waits for that decision
		auto query_state = Drive(*handle, check, true);
		if (handle->HasError()) {
			handle->ThrowError();
		}
		if (query_state == QueryResultState::FINISHED) {
			// A statement that sank no row finishes undecided, and Poll reporting FINISHED does not end the query,
			// so it is retained here, which does
			RetainClaimed(check);
		}
	} catch (...) {
		CloseAfterFailure(std::current_exception());
		throw;
	}
}

idx_t Result::RowCount(const InterruptCheck &check) {
	DUCKDB_PY_ASSERT_GIL_RELEASED();
	ThrowIfFailed();
	auto claim = ClaimWhileRunning();
	RetainClaimed(check);
	if (state != State::RETAINED) {
		throw InternalException("engine::Result::RowCount on a result that is not retained");
	}
	return handle->RowCount();
}

unique_ptr<DataChunk> Result::FetchChunk(const InterruptCheck &check) {
	DUCKDB_PY_ASSERT_GIL_RELEASED();
	D_ASSERT(!format.IsArrow());
	ThrowIfFailed();
	auto claim = ClaimWhileRunning();
	if (state == State::PENDING) {
		OpenStream();
		if (state == State::PENDING) {
			RetainClaimed(check);
		}
	}
	switch (state) {
	case State::STREAMING:
		return FetchStreamUnit<ChunkFormat>(check);
	case State::RETAINED: {
		retained_fetched = true;
		auto chunk = handle->FetchRaw();
		if (handle->HasError()) {
			handle->ThrowError();
		}
		return chunk;
	}
	default:
		return nullptr;
	}
}

unique_ptr<ArrowArrayWrapper> Result::FetchArray(const InterruptCheck &check) {
	DUCKDB_PY_ASSERT_GIL_RELEASED();
	D_ASSERT(format.IsArrow());
	ThrowIfFailed();
	auto claim = ClaimWhileRunning();
	if (state == State::PENDING) {
		OpenStream();
		if (state == State::PENDING) {
			RetainClaimed(check);
		}
	}
	switch (state) {
	case State::STREAMING:
		return FetchStreamUnit<ArrowFormat>(check);
	case State::RETAINED:
		retained_fetched = true;
		return handle->Fetch<ArrowFormat>();
	default:
		return nullptr;
	}
}

unique_ptr<ColumnDataCollection> Result::TakeChunks(const InterruptCheck &check) {
	DUCKDB_PY_ASSERT_GIL_RELEASED();
	ThrowIfFailed();
	// Claimed only while the query can still run engine work: rows already in the client need no connection
	auto claim = ClaimWhileRunning();
	return TakeChunksClaimed(check);
}

unique_ptr<ColumnDataCollection> Result::TakeChunksClaimed(const InterruptCheck &check) {
	DUCKDB_PY_ASSERT_GIL_RELEASED();
	D_ASSERT(!format.IsArrow());
	ThrowIfFailed();
	if (state == State::PENDING) {
		RetainClaimed(check);
	}
	if (state == State::RETAINED && !retained_fetched) {
		auto collection = handle->TakeCollection<ChunkFormat>();
		state = State::DRAINED;
		return collection;
	}
	auto collection = make_uniq<ColumnDataCollection>(Allocator::DefaultAllocator(), Types());
	if (state == State::RETAINED) {
		// Fetching copies out of the collection, so only the rows after the fetch cursor remain
		while (auto chunk = handle->FetchRaw()) {
			collection->Append(*chunk);
		}
		state = State::DRAINED;
	} else if (state == State::STREAMING) {
		while (auto chunk = FetchStreamUnit<ChunkFormat>(check)) {
			collection->Append(*chunk);
		}
	}
	return collection;
}

vector<unique_ptr<ArrowArrayWrapper>> Result::TakeArrays(const InterruptCheck &check) {
	DUCKDB_PY_ASSERT_GIL_RELEASED();
	D_ASSERT(format.IsArrow());
	ThrowIfFailed();
	// Claimed only while the query can still run engine work, as in TakeChunks
	auto claim = ClaimWhileRunning();
	vector<unique_ptr<ArrowArrayWrapper>> arrays;
	if (state == State::PENDING) {
		RetainClaimed(check);
	}
	if (state == State::RETAINED && retained_fetched) {
		while (auto array = handle->Fetch<ArrowFormat>()) {
			arrays.push_back(std::move(array));
		}
		state = State::DRAINED;
		return arrays;
	}
	if (state == State::RETAINED) {
		auto collection = handle->TakeCollection<ArrowFormat>();
		state = State::DRAINED;
		arrays.reserve(collection->size());
		for (auto &owner : *collection) {
			arrays.push_back(ArrowFormat::ShareArray(owner));
		}
		return arrays;
	}
	if (state == State::STREAMING) {
		while (auto array = FetchStreamUnit<ArrowFormat>(check)) {
			arrays.push_back(std::move(array));
		}
	}
	return arrays;
}

void Result::CopyArrowSchema(ArrowSchema &out) const {
	if (!format.IsArrow()) {
		throw InternalException("engine::Result::CopyArrowSchema on a result that is not in the Arrow format");
	}
	RequireMetadata();
	out.release = nullptr;
	if (duckdb_nanoarrow::ArrowSchemaDeepCopy(&arrow_schema.arrow_schema, &out) != NANOARROW_OK) {
		throw OutOfMemoryException("Failed to copy the Arrow schema of the query result");
	}
}

void Result::BuildArrowSchema(const vector<string> &schema_names, ArrowSchema &out) const {
	ConnectionClaim claim(*connection_state, *TryGetContext());
	BuildArrowSchemaClaimed(schema_names, out);
}

void Result::BuildArrowSchemaClaimed(const vector<string> &schema_names, ArrowSchema &out) const {
	auto context = TryGetContext();
	auto properties = client_properties;
	context->RunFunctionInTransaction(
	    [&]() { ArrowConverter::ToArrowSchema(&out, Types(), schema_names, properties); });
}

string Result::ToBox(BoxRendererContext &context, const BoxRendererConfig &config) {
	ThrowIfFailed();
	if (state != State::RETAINED) {
		throw InternalException("engine::Result::ToBox on a result that is not retained");
	}
	return handle->ToBox(context, config);
}

int64_t Result::ChangedRows() {
	ThrowIfFailed();
	if (state != State::RETAINED || Properties().return_type != StatementReturnType::CHANGED_ROWS) {
		return -1;
	}
	auto &collection = handle->Collection<ChunkFormat>();
	if (collection.Count() == 0) {
		return -1;
	}
	return collection.GetValue(0, 0).GetValue<int64_t>();
}

bool Result::Running() const {
	DUCKDB_PY_ASSERT_GIL_RELEASED();
	lock_guard<mutex> guard(handle_lock);
	if (state == State::PENDING) {
		return handle && handle->IsOpen();
	}
	if (state == State::STREAMING) {
		return stream && stream->IsOpen();
	}
	return false;
}

void Result::Close() {
	if (state == State::CLOSED) {
		return;
	}
	// Only a query that can still run waits here: a retained or drained one dropped its context when it completed, and
	// the client's destructors drop those with the GIL held
	if (state == State::PENDING || state == State::STREAMING) {
		DUCKDB_PY_ASSERT_GIL_RELEASED();
	}
	{
		lock_guard<mutex> guard(handle_lock);
		if (stream) {
			stream->Close();
		} else if (handle) {
			handle->Close();
		}
	}
	state = State::CLOSED;
}

void Result::EndAtExit(const vector<shared_ptr<Result>> &results) {
	DUCKDB_PY_ASSERT_GIL_RELEASED();
	struct Ending {
		Result &result;
		shared_ptr<ClientContext> context;
		bool unclaimable = false;
	};
	vector<Ending> running;
	for (auto &result : results) {
		auto context = result->context_owner.lock();
		if (!context) {
			continue;
		}
		if (result->state == State::PENDING || result->state == State::STREAMING) {
			// Only a query that may still run; a compare and swap without a lock, so it reaches a query whose thread
			// holds the context lock in a task
			context->Interrupt();
			running.push_back({*result, std::move(context), false});
		}
	}
	// One claim per connection, since its results share it; one second for the whole hook, since a claim another
	// thread holds frees only when that thread's call ends
	unordered_map<ConnectionState *, unique_ptr<ConnectionClaim>> claims;
	const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(1);
	while (true) {
		bool waiting = false;
		for (auto &entry : running) {
			auto &claim = claims[entry.result.connection_state.get()];
			if (claim || entry.unclaimable) {
				continue;
			}
			try {
				claim = make_uniq<ConnectionClaim>(*entry.result.connection_state, *entry.context);
			} catch (ResourceInUseException &) { // NOLINT: another thread holds the claim
				waiting = true;
			} catch (...) { // NOLINT: a result that cannot be claimed must not keep the others from ending
				entry.unclaimable = true;
			}
		}
		if (!waiting || std::chrono::steady_clock::now() >= deadline) {
			break;
		}
		std::this_thread::sleep_for(std::chrono::milliseconds(1));
	}
	for (auto &entry : running) {
		// Left open when its claim never freed: closing would wait for the context lock, held through a task that no
		// interrupt reaches, such as a blocking read
		if (!claims[entry.result.connection_state.get()]) {
			continue;
		}
		// Under the claim no other call can complete the query, so a result that completed while the hook waited is
		// not closed
		if (entry.result.state == State::PENDING || entry.result.state == State::STREAMING) {
			try {
				entry.result.Close();
			} catch (...) { // NOLINT: a result that fails to end must not keep the others running
			}
		}
		// The engine clears the flag only when a statement or a transaction begins, and a later exit handler can bind
		// inside an open transaction before either
		entry.context->ClearInterrupt();
	}
}

} // namespace engine
} // namespace duckdb

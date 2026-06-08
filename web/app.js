const statusLine = document.querySelector("#statusLine");
const taskGraph = document.querySelector("#taskGraph");
const timeline = document.querySelector("#timeline");
const approvalList = document.querySelector("#approvalList");
const reportList = document.querySelector("#reportList");
const memoryView = document.querySelector("#memoryView");

const metricDone = document.querySelector("#metricDone");
const metricFailed = document.querySelector("#metricFailed");
const metricBlocked = document.querySelector("#metricBlocked");
const metricGenerated = document.querySelector("#metricGenerated");

let busy = false;

async function api(path, options = {}) {
  const response = await fetch(path, {
    headers: { "Content-Type": "application/json" },
    ...options,
  });
  const data = await response.json();
  if (!response.ok) {
    throw new Error(data.error || "Request failed.");
  }
  return data;
}

function setBusy(value, message) {
  busy = value;
  document.querySelectorAll("button").forEach((button) => {
    button.disabled = value;
  });
  statusLine.textContent = message;
}

async function loadState() {
  const data = await api("/api/state");
  render(data);
}

async function runGoal(goal) {
  if (busy) return;
  setBusy(true, `Running goal: ${goal}`);
  try {
    const data = await api("/api/run", {
      method: "POST",
      body: JSON.stringify({ goal }),
    });
    render(data);
    statusLine.textContent = `Finished goal: ${goal}`;
  } catch (error) {
    statusLine.textContent = error.message;
  } finally {
    setBusy(false, statusLine.textContent);
  }
}

async function approve(taskId) {
  if (busy) return;
  setBusy(true, `Approving task: ${taskId}`);
  try {
    const data = await api("/api/approve", {
      method: "POST",
      body: JSON.stringify({ task_id: taskId }),
    });
    render(data);
    statusLine.textContent = `Approved and resumed: ${taskId}`;
  } catch (error) {
    statusLine.textContent = error.message;
  } finally {
    setBusy(false, statusLine.textContent);
  }
}

function render(data) {
  renderMetrics(data);
  renderTasks(data.tasks || []);
  renderTimeline(data.history || []);
  renderApprovals(data);
  renderReports(data.reports || []);
  memoryView.textContent = JSON.stringify(data.memory || {}, null, 2);
}

function renderMetrics(data) {
  const counts = data.status_counts || {};
  metricDone.textContent = counts.done || 0;
  metricFailed.textContent = counts.failed || 0;
  metricBlocked.textContent = counts.blocked || 0;
  metricGenerated.textContent = (data.goals?.generated_goals || []).length;
}

function renderTasks(tasks) {
  if (!tasks.length) {
    taskGraph.innerHTML = `<p class="empty">Run a goal to generate the task graph.</p>`;
    return;
  }

  taskGraph.innerHTML = tasks
    .map((task) => {
      const deps = task.blocked_by?.length ? task.blocked_by.join(", ") : "none";
      return `
        <article class="task-node">
          <span class="badge status-${escapeHtml(task.status)}">${escapeHtml(task.status)}</span>
          <h3>${escapeHtml(task.title)}</h3>
          <p>${escapeHtml(task.description)}</p>
          <p><strong>Tool:</strong> ${escapeHtml(task.tool_name || "none")}</p>
          <p><strong>Depends on:</strong> ${escapeHtml(deps)}</p>
        </article>
      `;
    })
    .join("");
}

function renderTimeline(history) {
  const recent = history.slice(-18).reverse();
  if (!recent.length) {
    timeline.innerHTML = `<p class="empty">No events yet.</p>`;
    return;
  }

  timeline.innerHTML = recent
    .map((event) => {
      const detail = summarizeDetail(event.detail || {});
      return `
        <article class="event">
          <strong>${escapeHtml(event.event || "event")}</strong>
          <code>${escapeHtml(event.task_id || "runtime")} / ${escapeHtml(event.tool_name || "no tool")}</code>
          <p>${escapeHtml(detail)}</p>
        </article>
      `;
    })
    .join("");
}

function renderApprovals(data) {
  const waiting = data.waiting_for_approval || [];
  const tasks = data.tasks || [];
  if (!waiting.length) {
    approvalList.innerHTML = `<p class="empty">No task is waiting for approval.</p>`;
    return;
  }

  approvalList.innerHTML = waiting
    .map((taskId) => {
      const task = tasks.find((item) => item.id === taskId) || { id: taskId };
      return `
        <article class="approval-item">
          <div>
            <strong>${escapeHtml(task.title || task.id)}</strong>
            <code>${escapeHtml(task.tool_name || "unknown tool")}</code>
          </div>
          <button class="primary" data-approve="${escapeHtml(taskId)}" type="button">Approve and resume</button>
        </article>
      `;
    })
    .join("");
}

function renderReports(reports) {
  if (!reports.length) {
    reportList.innerHTML = `<p class="empty">No markdown reports found.</p>`;
    return;
  }

  reportList.innerHTML = reports
    .map((report) => {
      return `
        <article class="report-item">
          <strong>${escapeHtml(report.name)}</strong>
          <code>${escapeHtml(report.path)}</code>
          <pre class="report-content">${escapeHtml(report.content)}</pre>
        </article>
      `;
    })
    .join("");
}

function summarizeDetail(detail) {
  if (detail.finding) return detail.finding;
  if (detail.message) return detail.message;
  if (detail.error) return detail.error;
  if (detail.result) return String(detail.result);
  if (detail.goal) return `Generated goal: ${detail.goal}`;
  return JSON.stringify(detail);
}

function escapeHtml(value) {
  return String(value)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#039;");
}

document.querySelector("#goalGrid").addEventListener("click", (event) => {
  const button = event.target.closest("button[data-goal]");
  if (!button) return;
  runGoal(button.dataset.goal);
});

approvalList.addEventListener("click", (event) => {
  const button = event.target.closest("button[data-approve]");
  if (!button) return;
  approve(button.dataset.approve);
});

document.querySelector("#runCustomButton").addEventListener("click", () => {
  const value = document.querySelector("#customGoal").value.trim() || "readme";
  runGoal(value);
});

document.querySelector("#refreshButton").addEventListener("click", () => {
  loadState().catch((error) => {
    statusLine.textContent = error.message;
  });
});

loadState().catch((error) => {
  statusLine.textContent = error.message;
});

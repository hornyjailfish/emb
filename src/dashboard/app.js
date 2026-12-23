const tasks = Object.create(null);
let searchResults = [];
let searchResponse = null;
let searchElapsedMs = null;

function element(tag, text) {
    const node = document.createElement(tag);
    node.textContent = text;
    return node;
}

async function api(path, options) {
    const response = await fetch(path, options);
    const body = await response
        .json()
        .catch(() => ({ detail: response.statusText }));
    if (!response.ok) {
        const detail =
            typeof body.detail === "string"
                ? body.detail
                : JSON.stringify(body.detail);
        throw new Error(detail || `HTTP ${response.status}`);
    }
    return body;
}

function renderTasks() {
    const body = document.getElementById("tasks");
    body.replaceChildren();
    const entries = Object.entries(tasks).sort(([a], [b]) =>
        a.localeCompare(b),
    );
    const statusCounts = Object.create(null);
    for (const [, task] of entries) {
        const status = task.status || "unknown";
        statusCounts[status] = (statusCounts[status] || 0) + 1;
    }
    document.getElementById("task-summary").textContent = entries.length
        ? `${entries.length} tasks · ${Object.entries(statusCounts)
              .map(([status, count]) => `${status}: ${count}`)
              .join(" · ")}`
        : "";
    if (!entries.length) {
        const row = document.createElement("tr");
        const cell = element("td", "No tasks yet.");
        cell.colSpan = 4;
        row.append(cell);
        body.append(row);
        return;
    }
    for (const [id, task] of entries) {
        const row = document.createElement("tr");
        row.append(
            element("td", id),
            element("td", task.status || "unknown"),
            element("td", task.kind || ""),
            element(
                "td",
                task.error || (task.dim ? `${task.dim} dimensions` : ""),
            ),
        );
        body.append(row);
    }
}

async function loadTasks() {
    try {
        const current = await api("/tasks");
        for (const [id, task] of Object.entries(current)) tasks[id] = task;
        renderTasks();
    } catch (error) {
        document.getElementById("stream-status").textContent =
            `task load failed: ${error.message}`;
    }
}

function resultImageUrl(reference) {
    if (typeof reference !== "string" || !reference) return "";
    if (
        reference.startsWith("http://") ||
        reference.startsWith("https://") ||
        reference.startsWith("data:image/")
    ) {
        return reference;
    }
    const separator = reference.indexOf(":/");
    if (separator <= 0) return "";
    const bucket = reference.slice(0, separator);
    const key = reference.slice(separator + 1);
    if (!bucket || !key.startsWith("/")) return "";
    const path = key
        .slice(1)
        .split("/")
        .map(encodeURIComponent)
        .join("/");
    return `/files/${encodeURIComponent(bucket)}/${path}`;
}

function formatScore(value) {
    const score = Number(value);
    return Number.isFinite(score) ? score.toFixed(4) : "n/a";
}

function resultViews(results) {
    return results.flatMap((parent) =>
        Array.isArray(parent.views) ? parent.views : [parent],
    );
}

function scoreSummary(views, key = "score") {
    const scores = views
        .map((view) => Number(view[key]))
        .filter(Number.isFinite);
    if (!scores.length) return "n/a";
    const mean =
        scores.reduce((sum, score) => sum + score, 0) / scores.length;
    return `min ${Math.min(...scores).toFixed(4)} · mean ${mean.toFixed(4)} · max ${Math.max(...scores).toFixed(4)}`;
}

function renderScoreDistribution(views) {
    const bands = [
        { label: "< 0", contains: (score) => score < 0 },
        {
            label: "0.00–0.19",
            contains: (score) => score >= 0 && score < 0.2,
        },
        {
            label: "0.20–0.39",
            contains: (score) => score >= 0.2 && score < 0.4,
        },
        {
            label: "0.40–0.59",
            contains: (score) => score >= 0.4 && score < 0.6,
        },
        {
            label: "0.60–0.79",
            contains: (score) => score >= 0.6 && score < 0.8,
        },
        {
            label: "0.80–0.99",
            contains: (score) => score >= 0.8 && score < 1,
        },
        { label: "≥ 1.00", contains: (score) => score >= 1 },
    ];
    const scores = views
        .map((view) => Number(view.score))
        .filter(Number.isFinite);
    const counts = bands.map(
        (band) => scores.filter(band.contains).length,
    );
    const largest = Math.max(1, ...counts);
    const body = document.getElementById("score-bands");
    body.replaceChildren();
    bands.forEach((band, index) => {
        const row = document.createElement("tr");
        const barCell = document.createElement("td");
        const bar = document.createElement("span");
        bar.className = "score-bar";
        bar.style.width = `${(counts[index] / largest) * 160}px`;
        barCell.append(bar);
        row.append(
            element("td", band.label),
            element("td", String(counts[index])),
            barCell,
        );
        body.append(row);
    });
}

function renderAnalytics(visibleViews, visibleParents) {
    const panel = document.getElementById("analytics");
    if (!searchResponse) {
        panel.hidden = true;
        document.getElementById("raw-response").textContent = "";
        return;
    }
    panel.hidden = false;
    const allViews = resultViews(searchResults);
    const elapsed =
        searchElapsedMs === null ? "n/a" : `${searchElapsedMs.toFixed(0)} ms`;
    document.getElementById("search-metrics").textContent =
        `${visibleParents}/${searchResults.length} markers · ${visibleViews.length}/${allViews.length} views visible · round trip ${elapsed} · scoring ${searchResponse.score_type || "megaloc"}`;
    const megalocViews = visibleViews.filter((view) =>
        Number.isFinite(Number(view.megaloc_score)),
    );
    document.getElementById("score-metrics").textContent =
        `Visible score: ${scoreSummary(visibleViews)}` +
        (megalocViews.length
            ? ` · MegaLoc: ${scoreSummary(megalocViews, "megaloc_score")}`
            : "");

    const rerank = searchResponse.rerank;
    if (rerank) {
        const xfeatViews = visibleViews.filter(
            (view) => view.xfeat && typeof view.xfeat === "object",
        );
        const statuses = Object.create(null);
        let matches = 0;
        let inliers = 0;
        for (const view of xfeatViews) {
            const xfeat = view.xfeat;
            const status = xfeat.status || "unknown";
            statuses[status] = (statuses[status] || 0) + 1;
            if (Number.isFinite(Number(xfeat.matches)))
                matches += Number(xfeat.matches);
            if (Number.isFinite(Number(xfeat.inliers)))
                inliers += Number(xfeat.inliers);
        }
        document.getElementById("xfeat-summary").textContent =
            `backend=${rerank.backend || "xfeat"} status=${rerank.status || "unknown"} candidate pool=${rerank.candidates ?? "n/a"}/${rerank.candidate_k ?? "n/a"} verified=${rerank.verified ?? "n/a"} degraded=${rerank.degraded ?? "n/a"}\n` +
            `Visible views: ${Object.entries(statuses)
                .map(([status, count]) => `${status}=${count}`)
                .join(" ") || "none"} · matches=${matches} · inliers=${inliers} · local evidence: ${scoreSummary(xfeatViews.map((view) => view.xfeat), "score")}`;
    } else {
        document.getElementById("xfeat-summary").textContent =
            "Not requested. Enable XFeat rerank to inspect matches, inliers, and local evidence.";
    }
    renderScoreDistribution(visibleViews);
    document.getElementById("raw-response").textContent = JSON.stringify(
        searchResponse,
        null,
        2,
    );
}

function renderResults() {
    const threshold = Number(document.getElementById("min-score").value);
    document.getElementById("min-score-value").textContent =
        threshold.toFixed(2);
    const body = document.getElementById("results");
    body.replaceChildren();
    let parentCount = 0;
    let viewCount = 0;
    const visibleViews = [];

    for (const parent of searchResults) {
        const sourceViews = Array.isArray(parent.views)
            ? parent.views
            : [parent];
        const views = sourceViews.filter(
            (view) => Number(view.score) >= threshold,
        );
        if (!views.length) continue;
        parentCount += 1;
        viewCount += views.length;
        visibleViews.push(...views);
        const viewList = document.createElement("ul");
        for (const view of views) {
            const item = document.createElement("li");
            const imageUrl = resultImageUrl(view.image_url);
            if (imageUrl) {
                const image = document.createElement("img");
                image.className = "result-image";
                image.loading = "lazy";
                image.src = imageUrl;
                image.alt = `Preview for ${view.id || "view"}`;
                image.onerror = () => {
                    image.hidden = true;
                };
                item.append(image);
            }
            item.append(
                element(
                    "span",
                    `${view.id || "view"}: ${formatScore(view.score)}` +
                        (view.megaloc_score !== undefined
                            ? ` fused · MegaLoc ${formatScore(view.megaloc_score)}`
                            : ""),
                ),
            );
            if (view.xfeat && typeof view.xfeat === "object") {
                const xfeat = view.xfeat;
                const details = element(
                    "div",
                    `XFeat ${xfeat.status || "unknown"} · matches ${xfeat.matches ?? "n/a"} · inliers ${xfeat.inliers ?? "n/a"} · ratio ${formatScore(xfeat.inlier_ratio)} · local ${formatScore(xfeat.score)}`,
                );
                details.className = "xfeat-details muted";
                item.append(details);
            }
            viewList.append(item);
        }
        const viewCell = document.createElement("td");
        viewCell.append(viewList);
        const row = document.createElement("tr");
        row.append(
            element("td", parent.id || "unknown"),
            element("td", formatScore(parent.score)),
            viewCell,
        );
        body.append(row);
    }

    document.getElementById("result-summary").textContent =
        searchResults.length
            ? `${parentCount} markers, ${viewCount} views with score >= ${threshold.toFixed(2)}`
            : "";
    renderAnalytics(visibleViews, parentCount);
    if (!parentCount) {
        const row = document.createElement("tr");
        const cell = element(
            "td",
            searchResults.length ? "No views pass the filter." : "No results.",
        );
        cell.colSpan = 3;
        row.append(cell);
        body.append(row);
    }
}

document
    .getElementById("search-form")
    .addEventListener("submit", async (event) => {
        event.preventDefault();
        const button = document.getElementById("search-button");
        const status = document.getElementById("search-status");
        const warnings = document.getElementById("warnings");
        const file = document.getElementById("image").files[0];
        if (!file) return;
        button.disabled = true;
        button.textContent = "Searching…";
        status.className = "";
        status.textContent = "Encoding and searching…";
        warnings.textContent = "";
        try {
            const imageUrl = await new Promise((resolve, reject) => {
                const reader = new FileReader();
                reader.onload = () => resolve(reader.result);
                reader.onerror = () =>
                    reject(new Error("Could not read the selected image"));
                reader.readAsDataURL(file);
            });
            const preview = document.getElementById("preview");
            preview.src = imageUrl;
            preview.hidden = false;
            const payload = {
                target: document.getElementById("target").value,
                image_url: imageUrl,
                top_k: Number(document.getElementById("top-k").value),
                include_images: true,
            };
            if (document.getElementById("rerank").checked) {
                payload.rerank = true;
                payload.rerank_candidate_k = Number(
                    document.getElementById("rerank-candidate-k").value,
                );
            }
            const startedAt = performance.now();
            const result = await api("/search", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify(payload),
            });
            searchElapsedMs = performance.now() - startedAt;
            searchResponse = result;
            searchResults = result.results || [];
            status.textContent = `Search complete: ${result.count || 0} markers returned.`;
            warnings.textContent = (result.warnings || []).join(" ");
            renderResults();
        } catch (error) {
            searchResults = [];
            searchResponse = null;
            searchElapsedMs = null;
            status.className = "error";
            status.textContent = error.message;
            renderResults();
        } finally {
            button.disabled = false;
            button.textContent = "Search";
        }
    });

document.getElementById("rerank").addEventListener("change", (event) => {
    document.getElementById("rerank-candidate-k").disabled =
        !event.target.checked;
});
document
    .getElementById("min-score")
    .addEventListener("input", renderResults);
document
    .getElementById("refresh-tasks")
    .addEventListener("click", loadTasks);

const events = new EventSource("/queue/stream");
events.onopen = () => {
    document.getElementById("stream-status").textContent = "live";
};
events.onerror = () => {
    document.getElementById("stream-status").textContent = "reconnecting";
};
events.onmessage = (event) => {
    const message = JSON.parse(event.data);
    if (message.type === "snapshot") {
        const data = message.data;
        document.getElementById("service-status").textContent =
            `model=${data.model}; database=${data.db_connected ? "connected" : "disconnected"}; queue=${data.queue_size}; pending=${data.pending}`;
    } else if (message.type === "task" && message.data.record_id) {
        tasks[message.data.record_id] = message.data;
        renderTasks();
    } else if (message.type === "shutdown") {
        document.getElementById("stream-status").textContent =
            "server shutting down";
    }
};

loadTasks();

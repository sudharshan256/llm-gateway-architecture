
const API_BASE = "";

let charts = {};

const elements = {
    totalRequests: document.getElementById("totalRequests"),
    successRate: document.getElementById("successRate"),
    failedRequests: document.getElementById("failedRequests"),
    averageLatency: document.getElementById("averageLatency"),
    totalTokens: document.getElementById("totalTokens"),
    estimatedCost: document.getElementById("estimatedCost"),
    lastUpdated: document.getElementById("lastUpdated"),
    refreshButton: document.getElementById("refreshButton"),
    periodSelect: document.getElementById("periodSelect"),
    errorMessage: document.getElementById("errorMessage")
};


// Formatting helpers

function formatNumber(value) {
    return Number(value || 0).toLocaleString("en-US");
}

function formatPercent(value) {
    return `${Number(value || 0).toFixed(2)}%`;
}

function formatLatency(value) {
    if (value === null || value === undefined) {
        return "N/A";
    }

    return `${Number(value).toFixed(2)} ms`;
}

function formatCost(value) {
    if (value === null || value === undefined) {
        return "Unknown";
    }

    return `$${Number(value).toFixed(6)}`;
}


// API requests

async function fetchAnalytics(endpoint, days) {
    const response = await fetch(
        `${API_BASE}/analytics/${endpoint}?days=${days}`
    );

    if (!response.ok) {
        throw new Error(
            `Analytics API failed: /analytics/${endpoint} (${response.status})`
        );
    }

    return await response.json();
}


// Chart management

function destroyChart(name) {
    if (charts[name]) {
        charts[name].destroy();
        delete charts[name];
    }
}


function showEmptyState(chartName, emptyElementId, hasData) {
    const canvas = document.getElementById(chartName);
    const emptyElement = document.getElementById(emptyElementId);

    canvas.classList.toggle("hidden", !hasData);
    emptyElement.classList.toggle("hidden", hasData);
}


function createChart(name, canvasId, type, labels, datasets, options = {}) {
    destroyChart(name);

    const canvas = document.getElementById(canvasId);

    charts[name] = new Chart(canvas, {
        type,
        data: {
            labels,
            datasets
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            plugins: {
                legend: {
                    labels: {
                        color: "#334155",
                        font: {
                            size: 12
                        }
                    }
                }
            },
            scales: type === "doughnut" || type === "pie" ? {} : {
                x: {
                    ticks: {
                        color: "#475569"
                    },
                    grid: {
                        color: "#eef0f4"
                    }
                },
                y: {
                    beginAtZero: true,
                    ticks: {
                        color: "#475569"
                    },
                    grid: {
                        color: "#eef0f4"
                    }
                }
            },
            ...options
        }
    });
}


// Update overview cards

function updateOverview(data) {
    elements.totalRequests.textContent =
        formatNumber(data.total_requests);

    elements.successRate.textContent =
        formatPercent(data.success_rate_percent);

    elements.failedRequests.textContent =
        formatNumber(data.failed_requests);

    elements.averageLatency.textContent =
        formatLatency(data.average_latency_ms);

    elements.totalTokens.textContent =
        formatNumber(data.total_tokens);

    elements.estimatedCost.textContent =
        formatCost(data.estimated_cost_usd);
}


// Provider charts

function updateProviderCharts(data) {
    const providers = data.providers || [];

    const hasProviderData = providers.length > 0;

    showEmptyState(
        "providerChart",
        "providerEmpty",
        hasProviderData
    );

    showEmptyState(
        "latencyChart",
        "latencyEmpty",
        providers.some(p => p.average_latency_ms !== null)
    );

    if (!hasProviderData) {
        destroyChart("providers");
        destroyChart("latency");
        return;
    }

    const labels = providers.map(p => p.provider);

    createChart(
        "providers",
        "providerChart",
        "bar",
        labels,
        [{
            label: "Requests",
            data: providers.map(p => p.requests),
            backgroundColor: "#818cf8",
            borderRadius: 6
        }]
    );

    const latencyProviders = providers.filter(
        p => p.average_latency_ms !== null
    );

    if (latencyProviders.length > 0) {
        createChart(
            "latency",
            "latencyChart",
            "bar",
            latencyProviders.map(p => p.provider),
            [{
                label: "Average Latency (ms)",
                data: latencyProviders.map(p => p.average_latency_ms),
                backgroundColor: "#38bdf8",
                borderRadius: 6
            }]
        );
    } else {
        destroyChart("latency");
    }
}


// Cache chart

function updateCacheChart(data) {
    const hits = data.cache_hits || 0;
    const misses = data.cache_misses || 0;

    const hasData = data.total_requests > 0;

    showEmptyState("cacheChart", "cacheEmpty", hasData);

    document.getElementById("cacheSummary").textContent =
        `Hit rate: ${formatPercent(data.cache_hit_rate_percent)}`;

    if (!hasData) {
        destroyChart("cache");
        return;
    }

    createChart(
        "cache",
        "cacheChart",
        "doughnut",
        ["Cache Hits", "Cache Misses"],
        [{
            data: [hits, misses],
            backgroundColor: ["#34d399", "#818cf8"],
            borderWidth: 0
        }],
        {
            cutout: "65%"
        }
    );
}


// Token chart

function updateTokenChart(data) {
    const prompt = data.prompt_tokens || 0;
    const completion = data.completion_tokens || 0;

    const hasData = prompt + completion > 0;

    showEmptyState("tokenChart", "tokenEmpty", hasData);

    if (!hasData) {
        destroyChart("tokens");
        return;
    }

    createChart(
        "tokens",
        "tokenChart",
        "doughnut",
        ["Prompt Tokens", "Completion Tokens"],
        [{
            data: [prompt, completion],
            backgroundColor: ["#818cf8", "#38bdf8"],
            borderWidth: 0
        }],
        {
            cutout: "65%"
        }
    );
}


// ML routing charts

function updateRoutingCharts(data) {
    const distribution = data.complexity_distribution || {};

    const labels = Object.keys(distribution);
    const values = Object.values(distribution);

    const hasData = labels.length > 0;

    showEmptyState(
        "complexityChart",
        "complexityEmpty",
        hasData
    );

    if (!hasData) {
        destroyChart("complexity");
    } else {
        createChart(
            "complexity",
            "complexityChart",
            "bar",
            labels,
            [{
                label: "Number of Prompts",
                data: values,
                backgroundColor: "#a78bfa",
                borderRadius: 6
            }]
        );
    }

    document.getElementById("fallbackRequests").textContent =
        formatNumber(data.fallback_requests);

    document.getElementById("fallbackRate").textContent =
        formatPercent(data.fallback_rate_percent);
}


// Main dashboard loading function

async function loadDashboard() {
    const days = elements.periodSelect.value;

    elements.refreshButton.disabled = true;
    elements.refreshButton.textContent = "Loading...";
    elements.errorMessage.classList.add("hidden");

    try {
        const [
            overview,
            providers,
            cache,
            costs,
            routing
        ] = await Promise.all([
            fetchAnalytics("overview", days),
            fetchAnalytics("providers", days),
            fetchAnalytics("cache", days),
            fetchAnalytics("costs", days),
            fetchAnalytics("routing", days)
        ]);

        updateOverview(overview);
        updateProviderCharts(providers);
        updateCacheChart(cache);
        updateTokenChart(costs);
        updateRoutingCharts(routing);

        elements.lastUpdated.textContent =
            `Last updated: ${new Date().toLocaleTimeString()}`;

    } catch (error) {
        console.error("Dashboard loading error:", error);

        elements.errorMessage.textContent =
            `Unable to load dashboard data. ${error.message}`;

        elements.errorMessage.classList.remove("hidden");

    } finally {
        elements.refreshButton.disabled = false;
        elements.refreshButton.textContent = "↻ Refresh";
    }
}


// Event listeners

elements.refreshButton.addEventListener(
    "click",
    loadDashboard
);

elements.periodSelect.addEventListener(
    "change",
    loadDashboard
);


// Initial load

document.addEventListener("DOMContentLoaded", loadDashboard);


// Smooth sidebar navigation

const navigationLinks = document.querySelectorAll(".nav-link");

navigationLinks.forEach(link => {
    link.addEventListener("click", event => {
        event.preventDefault();

        const targetId = link.getAttribute("href");
        const target = document.querySelector(targetId);

        if (!target) return;

        target.scrollIntoView({
            behavior: "smooth",
            block: "start"
        });

        navigationLinks.forEach(item => {
            item.classList.remove("active");
        });

        link.classList.add("active");
    });
});


// Automatically highlight the section currently being viewed

const sections = document.querySelectorAll("main section");

const sectionObserver = new IntersectionObserver(entries => {
    entries.forEach(entry => {
        if (entry.isIntersecting) {
            navigationLinks.forEach(link => {
                link.classList.toggle(
                    "active",
                    link.getAttribute("href") === `#${entry.target.id}`
                );
            });
        }
    });
}, {
    rootMargin: "-15% 0px -65% 0px"
});

sections.forEach(section => {
    sectionObserver.observe(section);
});

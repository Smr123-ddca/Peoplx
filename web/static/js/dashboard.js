/* Peoplx Lightweight Vanilla JS State Polling & Synchronized Controls */
(function () {
    "use strict";

    let lastVersion = null;
    const POLL_INTERVAL_MS = 2000;

    function setText(id, val) {
        const el = document.getElementById(id);
        if (el) el.textContent = val;
    }

    function updateStatusUI(payload) {
        const state = payload.state || {};
        const hw = payload.hardware || {};
        const sys = payload.system || {};
        const model = payload.model || {};

        // Topbar pills
        const sysStatus = state.system_status || "ONLINE";
        setText("topbar-status-text", sysStatus);
        const dot = document.getElementById("topbar-status-dot");
        if (dot) {
            dot.className = "dot " + (sysStatus === "PROCESSING" ? "processing" : sysStatus === "ERROR" ? "error" : "online");
        }

        const leds = hw.leds || {};
        setText("topbar-led-text", `LED: ${leds.state || "IDLE"}`);
        const gDot = document.getElementById("topbar-led-green");
        const rDot = document.getElementById("topbar-led-red");
        if (gDot) gDot.className = "dot" + (leds.green_on ? " green" : "");
        if (rDot) rDot.className = "dot" + (leds.red_on ? " red" : "");

        // Metric Cards (Dashboard)
        setText("metric-count", state.latest_count !== null && state.latest_count !== undefined ? String(state.latest_count) : "--");
        setText("metric-count-sub", state.current_image_name ? `${state.current_source || "image"}: ${state.current_image_name}` : "No image processed yet");

        setText(
            "metric-time",
            state.latest_processing_time !== null && state.latest_processing_time !== undefined
                ? `${Number(state.latest_processing_time).toFixed(2)}s`
                : "--"
        );
        setText(
            "metric-model-sub",
            `${model.backend || "--"} | imgsz=${state.latest_imgsz || model.imgsz || 320} | conf=${state.latest_conf || model.conf || 0.25}`
        );

        const cpuTxt = sys.cpu_percent !== null && sys.cpu_percent !== undefined ? `${sys.cpu_percent}%` : "--";
        const ramTxt = sys.ram ? `${sys.ram.used_mb} / ${sys.ram.total_mb} MB` : "--";
        setText("metric-cpu-ram", cpuTxt);
        setText("metric-ram-sub", `RAM: ${ramTxt}`);

        setText("metric-hw-mode", (hw.mode || "simulation").toUpperCase());
        const dispLines = (hw.display && hw.display.lines) || [];
        setText("metric-hw-sub", dispLines[0] ? dispLines.join(" | ").trim() : "Display ready");

        // Results Section (Dashboard & Processing)
        setText("res-count", state.latest_count !== null && state.latest_count !== undefined ? String(state.latest_count) : "--");
        setText("res-time", state.latest_processing_time !== null && state.latest_processing_time !== undefined ? `${state.latest_processing_time} s` : "--");
        setText("res-conf", state.latest_conf !== null && state.latest_conf !== undefined ? String(state.latest_conf) : String(model.conf || 0.25));
        setText("res-backend", state.latest_backend ? `${state.latest_model || "yolov8n"} (${state.latest_backend})` : (model.backend || "auto"));

        const origImg = document.getElementById("result-original-img");
        const origEmpty = document.getElementById("result-original-empty");
        if (origImg && origEmpty) {
            if (state.original_preview_url) {
                if (origImg.getAttribute("src") !== state.original_preview_url) {
                    origImg.setAttribute("src", state.original_preview_url);
                }
                origImg.style.display = "block";
                origEmpty.style.display = "none";
            } else {
                origImg.style.display = "none";
                origEmpty.style.display = "block";
            }
        }

        const annImg = document.getElementById("result-annotated-img");
        const annEmpty = document.getElementById("result-annotated-empty");
        if (annImg && annEmpty) {
            if (state.annotated_preview_url) {
                if (annImg.getAttribute("src") !== state.annotated_preview_url) {
                    annImg.setAttribute("src", state.annotated_preview_url);
                }
                annImg.style.display = "block";
                annEmpty.style.display = "none";
            } else {
                annImg.style.display = "none";
                annEmpty.style.display = "block";
            }
        }

        // Sample selection sync (Samples page & Hardware page)
        const totalSamples = state.total_samples || 0;
        const selIdx = state.selected_sample_index || 0;
        const selSample = state.selected_sample;
        setText("sample-indicator", totalSamples > 0 ? `Sample ${selIdx + 1} of ${totalSamples}` : "0 Samples");
        setText("sample-filename", selSample ? selSample.filename : "None");

        const samplePreviewImg = document.getElementById("sample-selected-preview");
        if (samplePreviewImg && selSample) {
            if (samplePreviewImg.getAttribute("src") !== selSample.url) {
                samplePreviewImg.setAttribute("src", selSample.url);
            }
        }

        document.querySelectorAll(".sample-card").forEach((card) => {
            const idx = parseInt(card.getAttribute("data-index"), 10);
            card.classList.toggle("selected", idx === selIdx);
        });

        // Hardware Page Sync (4-line 0.96" OLED mirror)
        for (let i = 0; i < 4; i++) {
            if (dispLines[i] !== undefined) {
                setText(`hw-display-line${i + 1}`, dispLines[i]);
            }
        }
        setText("hw-led-state", leds.state || "IDLE");
        const hwGreenDot = document.getElementById("hw-green-dot");
        const hwRedDot = document.getElementById("hw-red-dot");
        if (hwGreenDot) hwGreenDot.className = "dot" + (leds.green_on ? " green" : "");
        if (hwRedDot) hwRedDot.className = "dot" + (leds.red_on ? " red" : "");

        const btns = hw.buttons || {};
        setText("hw-next-presses", String(btns.next_presses || 0));
        setText("hw-prev-presses", String(btns.prev_presses || 0));

        // Disable process buttons while busy
        const busy = Boolean(state.is_processing);
        document.querySelectorAll(".js-process-btn").forEach((b) => {
            b.disabled = busy;
        });

        // Surface processing feedback banner if present
        const statusBanner = document.getElementById("global-process-feedback");
        if (statusBanner) {
            if (state.system_status === "PROCESSING") {
                statusBanner.className = "feedback info";
                statusBanner.textContent = `Processing ${state.current_image_name || "image"} on Raspberry Pi CPU...`;
                statusBanner.style.display = "block";
            } else if (state.system_status === "ERROR" && state.error_message) {
                statusBanner.className = "feedback err";
                statusBanner.textContent = `Error: ${state.error_message}`;
                statusBanner.style.display = "block";
            } else if (lastVersion !== null && lastVersion !== state.version && state.annotated_preview_url) {
                statusBanner.className = "feedback ok";
                statusBanner.textContent = `Completed: Estimated ${state.latest_count} people in ${state.latest_processing_time}s.`;
                statusBanner.style.display = "block";
            }
        }

        lastVersion = state.version;
    }

    async function pollStatus() {
        try {
            const resp = await fetch("/api/status", { cache: "no-store" });
            if (resp.ok) {
                const data = await resp.json();
                updateStatusUI(data);
            }
        } catch (err) {
            setText("topbar-status-text", "OFFLINE");
        }
    }

    window.Peoplx = {
        pollStatus: pollStatus,

        async sampleAction(endpoint, bodyObj) {
            const resp = await fetch(endpoint, {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: bodyObj ? JSON.stringify(bodyObj) : undefined,
            });
            await pollStatus();
            return resp.json();
        },

        async processSource(source) {
            const confEl = document.getElementById("cfg-conf");
            const imgszEl = document.getElementById("cfg-imgsz");
            const body = {
                source: source,
                conf: confEl ? parseFloat(confEl.value) : 0.25,
                imgsz: imgszEl ? parseInt(imgszEl.value, 10) : 320,
            };
            const resp = await fetch("/api/process", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify(body),
            });
            const data = await resp.json();
            const fb = document.getElementById("global-process-feedback");
            if (!resp.ok && fb) {
                fb.className = "feedback err";
                fb.textContent = data.error || "Failed to start processing.";
                fb.style.display = "block";
            }
            await pollStatus();
        },

        async simulateHardwareButton(btn) {
            await fetch("/api/hardware/simulate-button", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ button: btn }),
            });
            await pollStatus();
        },

        async clearHistory(deleteFiles) {
            const msg = deleteFiles
                ? "Delete ALL history records and stored uploaded/processed images?"
                : "Clear SQLite history log entries? (Stored image files will be kept.)";
            if (!window.confirm(msg)) return;

            const resp = await fetch("/api/history/clear", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ delete_files: Boolean(deleteFiles) }),
            });
            if (resp.ok) {
                window.location.reload();
            }
        },
    };

    document.addEventListener("DOMContentLoaded", function () {
        pollStatus();
        setInterval(pollStatus, POLL_INTERVAL_MS);
    });
})();

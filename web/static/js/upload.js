/* Peoplx Upload Dropzone & Client Validation */
(function () {
    "use strict";

    const ALLOWED_TYPES = new Set(["image/jpeg", "image/png"]);
    const MAX_BYTES = 10 * 1024 * 1024; // 10 MB

    document.addEventListener("DOMContentLoaded", function () {
        const dropzone = document.getElementById("upload-dropzone");
        const fileInput = document.getElementById("upload-file-input");
        const browseBtn = document.getElementById("upload-browse-btn");
        const resetBtn = document.getElementById("upload-reset-btn");
        const feedback = document.getElementById("upload-feedback");
        const previewImg = document.getElementById("result-original-img");
        const previewEmpty = document.getElementById("result-original-empty");

        if (!dropzone || !fileInput) return;

        function showFeedback(msg, kind) {
            if (!feedback) return;
            feedback.className = "feedback " + (kind || "info");
            feedback.textContent = msg;
            feedback.style.display = "block";
        }

        async function handleFile(file) {
            if (!file) return;

            const extOk = /\.(jpe?g|png)$/i.test(file.name);
            if (!extOk && !ALLOWED_TYPES.has(file.type)) {
                showFeedback("Rejected: Only JPG, JPEG, and PNG images are supported.", "err");
                return;
            }
            if (file.size === 0) {
                showFeedback("Rejected: File is empty.", "err");
                return;
            }
            if (file.size > MAX_BYTES) {
                showFeedback("Rejected: File exceeds 10 MB limit.", "err");
                return;
            }

            showFeedback(`Uploading ${file.name} (${(file.size / 1024).toFixed(1)} KB)...`, "info");

            const formData = new FormData();
            formData.append("file", file);

            try {
                const resp = await fetch("/api/upload", {
                    method: "POST",
                    body: formData,
                });
                const data = await resp.json();
                if (!resp.ok) {
                    showFeedback(data.error || "Upload failed.", "err");
                    return;
                }

                showFeedback(
                    `Ready: ${data.file.original_name} (${data.file.width}x${data.file.height}) stored on Raspberry Pi.`,
                    "ok"
                );
                if (previewImg && previewEmpty) {
                    previewImg.setAttribute("src", data.file.url);
                    previewImg.style.display = "block";
                    previewEmpty.style.display = "none";
                }
                if (window.Peoplx) {
                    await window.Peoplx.pollStatus();
                }
            } catch (err) {
                showFeedback("Network error while uploading image.", "err");
            }
        }

        if (browseBtn) {
            browseBtn.addEventListener("click", function (e) {
                e.stopPropagation();
                fileInput.click();
            });
        }

        dropzone.addEventListener("click", function () {
            fileInput.click();
        });

        fileInput.addEventListener("change", function () {
            if (fileInput.files && fileInput.files[0]) {
                handleFile(fileInput.files[0]);
            }
        });

        dropzone.addEventListener("dragover", function (e) {
            e.preventDefault();
            dropzone.classList.add("dragover");
        });

        dropzone.addEventListener("dragleave", function () {
            dropzone.classList.remove("dragover");
        });

        dropzone.addEventListener("drop", function (e) {
            e.preventDefault();
            dropzone.classList.remove("dragover");
            if (e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files[0]) {
                handleFile(e.dataTransfer.files[0]);
            }
        });

        if (resetBtn) {
            resetBtn.addEventListener("click", async function () {
                fileInput.value = "";
                await fetch("/api/upload/clear", { method: "POST" });
                showFeedback("Upload selection cleared.", "info");
                if (window.Peoplx) {
                    await window.Peoplx.pollStatus();
                }
            });
        }
    });
})();

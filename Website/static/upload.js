/* =========================================================
   SegmaFusion Lite — satellite upload page
   ========================================================= */

(function () {
    "use strict";

    var form = document.getElementById("uploadForm");

    if (!form) {
        return;
    }

    var input = document.getElementById("imageInput");
    var dropzone = document.getElementById("dropzone");
    var previewPanel = document.getElementById("previewPanel");
    var previewImage = document.getElementById("previewImage");
    var fileInfo = document.getElementById("fileInfo");
    var removeButton = document.getElementById("removeImage");
    var errorBox = document.getElementById("uploadError");
    var startButton = document.getElementById("startButton");
    var processing = document.getElementById("processingScreen");

    var ALLOWED_EXTENSIONS = /\.(jpe?g|png)$/i;
    var ALLOWED_TYPES = ["image/jpeg", "image/png"];
    var MAX_BYTES = 10 * 1024 * 1024;
    var previewURL = null;

    function showError(message) {
        if (!errorBox) {
            return;
        }

        errorBox.textContent = message;
        errorBox.classList.add("is-visible");
    }

    function clearError() {
        if (!errorBox) {
            return;
        }

        errorBox.textContent = "";
        errorBox.classList.remove("is-visible");
    }

    function releasePreview() {
        if (previewURL) {
            URL.revokeObjectURL(previewURL);
            previewURL = null;
        }
    }

    function resetFile() {
        input.value = "";
        releasePreview();
        previewImage.removeAttribute("src");
        previewPanel.classList.remove("is-visible");
        fileInfo.textContent = "";
        startButton.disabled = true;
        clearError();
    }

    function validateFile(file) {
        if (!file) {
            return "Please choose a satellite image first.";
        }

        if (!ALLOWED_EXTENSIONS.test(file.name)) {
            return "Unsupported file type. Please select a JPG, JPEG or PNG image.";
        }

        // Some browsers leave file.type empty for valid images.
        if (file.type && ALLOWED_TYPES.indexOf(file.type) === -1) {
            return "Unsupported image format. Please select a JPG, JPEG or PNG image.";
        }

        if (file.size === 0) {
            return "The selected file is empty. Please choose another image.";
        }

        if (file.size > MAX_BYTES) {
            return "This image is larger than 10 MB. Please choose a smaller file.";
        }

        return null;
    }

    function displayFile(file) {
        clearError();

        var problem = validateFile(file);

        if (problem) {
            resetFile();
            showError(problem);
            return;
        }

        releasePreview();
        previewURL = URL.createObjectURL(file);
        previewImage.src = previewURL;

        var sizeMB = (file.size / (1024 * 1024)).toFixed(2);
        fileInfo.textContent = file.name + " · " + sizeMB + " MB";

        previewPanel.classList.add("is-visible");
        startButton.disabled = false;
    }

    input.addEventListener("change", function () {
        displayFile(input.files[0]);
    });

    if (removeButton) {
        removeButton.addEventListener("click", function () {
            resetFile();
        });
    }

    /* Open the picker from the dropzone for keyboard and touch users. */
    dropzone.addEventListener("keydown", function (event) {
        if (event.key === "Enter" || event.key === " ") {
            event.preventDefault();
            input.click();
        }
    });

    ["dragenter", "dragover"].forEach(function (eventName) {
        dropzone.addEventListener(eventName, function (event) {
            event.preventDefault();
            dropzone.classList.add("is-dragover");
        });
    });

    ["dragleave", "dragend"].forEach(function (eventName) {
        dropzone.addEventListener(eventName, function (event) {
            dropzone.classList.remove("is-dragover");
        });
    });

    dropzone.addEventListener("drop", function (event) {
        event.preventDefault();
        dropzone.classList.remove("is-dragover");

        var files = event.dataTransfer && event.dataTransfer.files;

        if (!files || !files.length) {
            return;
        }

        var transfer = new DataTransfer();
        transfer.items.add(files[0]);
        input.files = transfer.files;

        displayFile(files[0]);
    });

    form.addEventListener("submit", function (event) {
        clearError();

        if (!input.files || !input.files.length) {
            event.preventDefault();
            showError("Please select a satellite image before running segmentation.");
            return;
        }

        var problem = validateFile(input.files[0]);

        if (problem) {
            event.preventDefault();
            showError(problem);
            return;
        }

        startButton.disabled = true;
        startButton.textContent = "Analyzing image…";

        if (processing) {
            processing.classList.add("is-visible");
        }
    });
})();

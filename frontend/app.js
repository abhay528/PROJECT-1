/**
 * AI Compression System - Frontend Application
 * Vanilla JS SPA for file analysis and compression
 */
document.addEventListener('DOMContentLoaded', () => {
    // DOM element references
    const dropArea = document.querySelector('#drop-area');
    const fileInput = document.querySelector('#file-input');
    const fileInfo = document.querySelector('#file-info');
    const fileNameEl = document.querySelector('#file-name');
    const fileSizeEl = document.querySelector('#file-size');
    const btnClear = document.querySelector('#btn-clear');
    const analysisPanel = document.querySelector('#analysis-panel');
    const progressSection = document.querySelector('#progress-section');
    const progressFill = document.querySelector('#progress-fill');
    const progressStatus = document.querySelector('#progress-status');
    const resultsPanel = document.querySelector('#results-panel');
    const darkModeToggle = document.querySelector('#dark-mode-toggle');
    const btnCompress = document.querySelector('#btn-compress');
    const btnDownload = document.querySelector('#btn-download');
    const toastContainer = document.querySelector('#toast-container');

    // State
    let currentFile = null;
    let analysisData = null;
    let compressedBlob = null;
    let downloadUrl = null;

    // ==========================================
    // Dark Mode
    // ==========================================
    function initDarkMode() {
        const savedPreference = localStorage.getItem('darkMode');
        if (savedPreference === 'true') {
            document.body.classList.add('dark-mode');
            updateDarkModeIcon(true);
        }
    }

    function toggleDarkMode() {
        const isDark = document.body.classList.toggle('dark-mode');
        localStorage.setItem('darkMode', isDark.toString());
        updateDarkModeIcon(isDark);
    }

    function updateDarkModeIcon(isDark) {
        const icon = darkModeToggle.querySelector('i');
        icon.className = isDark ? 'fas fa-sun' : 'fas fa-moon';
    }

    darkModeToggle.addEventListener('click', toggleDarkMode);
    initDarkMode();

    // ==========================================
    // Drag and Drop
    // ==========================================
    const dragEvents = ['dragenter', 'dragover', 'dragleave', 'drop'];
    dragEvents.forEach(eventName => {
        dropArea.addEventListener(eventName, (e) => {
            e.preventDefault();
            e.stopPropagation();
        });
    });

    ['dragenter', 'dragover'].forEach(eventName => {
        dropArea.addEventListener(eventName, () => {
            dropArea.classList.add('dragover');
        });
    });

    ['dragleave', 'drop'].forEach(eventName => {
        dropArea.addEventListener(eventName, () => {
            dropArea.classList.remove('dragover');
        });
    });

    dropArea.addEventListener('drop', (e) => {
        const files = e.dataTransfer.files;
        if (files.length > 0) {
            processFile(files[0]);
        }
    });

    dropArea.addEventListener('click', () => {
        fileInput.click();
    });

    fileInput.addEventListener('change', (e) => {
        if (e.target.files.length > 0) {
            processFile(e.target.files[0]);
        }
    });

    // ==========================================
    // Clear / Reset
    // ==========================================
    btnClear.addEventListener('click', (e) => {
        e.stopPropagation();
        resetState();
    });

    function resetState() {
        currentFile = null;
        analysisData = null;
        compressedBlob = null;
        if (downloadUrl) {
            URL.revokeObjectURL(downloadUrl);
            downloadUrl = null;
        }
        fileInput.value = '';
        fileInfo.classList.add('hidden');
        analysisPanel.classList.add('hidden');
        progressSection.classList.add('hidden');
        resultsPanel.classList.add('hidden');
    }

    // ==========================================
    // Process File
    // ==========================================
    function processFile(file) {
        currentFile = file;
        compressedBlob = null;
        if (downloadUrl) {
            URL.revokeObjectURL(downloadUrl);
            downloadUrl = null;
        }

        // Show file info
        fileNameEl.textContent = file.name;
        fileSizeEl.textContent = formatFileSize(file.size);
        fileInfo.classList.remove('hidden');

        // Hide previous results
        analysisPanel.classList.add('hidden');
        progressSection.classList.add('hidden');
        resultsPanel.classList.add('hidden');

        // Auto-trigger analysis
        analyzeFile(file);
    }

    // ==========================================
    // Analyze File
    // ==========================================
    async function analyzeFile(file) {
        try {
            const formData = new FormData();
            formData.append('file', file);

            const response = await fetch('/api/analyze', {
                method: 'POST',
                body: formData
            });

            if (!response.ok) {
                const errorData = await response.json().catch(() => null);
                const message = errorData && errorData.detail
                    ? errorData.detail
                    : 'Analysis failed. Please try again.';
                showToast(message, 'error');
                return;
            }

            analysisData = await response.json();
            displayAnalysis(analysisData);
        } catch (error) {
            showToast('Network error during analysis. Please check your connection.', 'error');
        }
    }

    function displayAnalysis(data) {
        // File type badge
        const fileTypeEl = document.querySelector('#stat-file-type');
        fileTypeEl.textContent = data.file_type || 'unknown';

        // Entropy bar
        const entropyFill = document.querySelector('.entropy-fill');
        const entropyValue = document.querySelector('#entropy-value');
        const entropy = data.shannon_entropy || 0;
        const entropyPercent = (entropy / 8) * 100;
        entropyFill.style.width = entropyPercent + '%';
        entropyValue.textContent = entropy.toFixed(2) + ' / 8';

        // Compressibility score
        const compressibilityEl = document.querySelector('#stat-compressibility');
        const score = data.compressibility_score || 0;
        compressibilityEl.textContent = (score * 100).toFixed(1) + '%';

        // Printable ratio
        const printableEl = document.querySelector('#stat-printable');
        const printableRatio = data.printable_char_ratio || 0;
        printableEl.textContent = (printableRatio * 100).toFixed(1) + '%';

        // Unique bytes
        const uniqueBytesEl = document.querySelector('#stat-unique-bytes');
        uniqueBytesEl.textContent = (data.unique_byte_count || 0) + ' / 256';

        // Predicted algorithm
        const algorithmEl = document.querySelector('#stat-algorithm');
        algorithmEl.textContent = data.predicted_algorithm || 'N/A';

        // Confidence
        const confidenceEl = document.querySelector('#stat-confidence');
        const confidence = data.confidence || 0;
        confidenceEl.textContent = (confidence * 100).toFixed(1) + '%';

        // Entropy level
        const entropyLevelEl = document.querySelector('#stat-entropy-level');
        entropyLevelEl.textContent = data.entropy_level || 'unknown';
        entropyLevelEl.className = 'stat-value badge';
        if (data.entropy_level === 'low') {
            entropyLevelEl.classList.add('badge-success');
        } else if (data.entropy_level === 'medium') {
            entropyLevelEl.classList.add('badge-warning');
        } else if (data.entropy_level === 'high') {
            entropyLevelEl.classList.add('badge-warning');
        }

        // Show analysis panel
        analysisPanel.classList.remove('hidden');
        smoothScrollTo(analysisPanel);
    }

    // ==========================================
    // Compress File
    // ==========================================
    btnCompress.addEventListener('click', () => {
        if (!currentFile) {
            showToast('No file selected for compression.', 'warning');
            return;
        }
        compressFile(currentFile);
    });

    async function compressFile(file) {
        // Show progress
        progressSection.classList.remove('hidden');
        resultsPanel.classList.add('hidden');
        progressStatus.textContent = 'Compressing your file...';
        smoothScrollTo(progressSection);

        try {
            const formData = new FormData();
            formData.append('file', file);

            if (analysisData && analysisData.predicted_algorithm) {
                formData.append('algorithm', analysisData.predicted_algorithm);
            }

            const response = await fetch('/api/compress', {
                method: 'POST',
                body: formData
            });

            if (!response.ok) {
                progressSection.classList.add('hidden');
                const errorData = await response.json().catch(() => null);
                const message = errorData && errorData.detail
                    ? errorData.detail
                    : 'Compression failed. Please try again.';
                showToast(message, 'error');
                return;
            }

            // Parse stats from header
            const statsHeader = response.headers.get('X-Compression-Stats');
            let stats = null;
            if (statsHeader) {
                try {
                    stats = JSON.parse(statsHeader);
                } catch (e) {
                    // Header parsing failed, continue without stats
                }
            }

            // Get compressed file blob
            compressedBlob = await response.blob();

            // Hide progress, show results
            progressSection.classList.add('hidden');
            displayResults(stats);
        } catch (error) {
            progressSection.classList.add('hidden');
            showToast('Network error during compression. Please check your connection.', 'error');
        }
    }

    function displayResults(stats) {
        if (!stats) {
            showToast('Compression completed but stats unavailable.', 'warning');
            resultsPanel.classList.remove('hidden');
            return;
        }

        // Original size
        const originalSizeEl = document.querySelector('#result-original-size');
        originalSizeEl.textContent = formatFileSize(stats.original_size);

        // Compressed size
        const compressedSizeEl = document.querySelector('#result-compressed-size');
        compressedSizeEl.textContent = formatFileSize(stats.compressed_size);

        // Compression ratio
        const ratioEl = document.querySelector('#result-ratio');
        const ratio = stats.compression_ratio || 0;
        ratioEl.textContent = ratio.toFixed(1) + '%';

        // Algorithm used
        const algorithmEl = document.querySelector('#result-algorithm');
        algorithmEl.textContent = stats.algorithm_used || 'N/A';

        // Time taken
        const timeEl = document.querySelector('#result-time');
        const timeMs = stats.time_taken_ms || 0;
        timeEl.textContent = timeMs.toFixed(0) + ' ms';

        // Space saved
        const spaceSavedEl = document.querySelector('#result-space-saved');
        spaceSavedEl.textContent = formatFileSize(stats.space_saved_bytes || 0) +
            ' (' + (stats.space_saved_percent || 0).toFixed(1) + '%)';

        // Show results
        resultsPanel.classList.remove('hidden');
        smoothScrollTo(resultsPanel);
    }

    // ==========================================
    // Download
    // ==========================================
    btnDownload.addEventListener('click', () => {
        if (!compressedBlob) {
            showToast('No compressed file available.', 'warning');
            return;
        }

        if (downloadUrl) {
            URL.revokeObjectURL(downloadUrl);
        }

        downloadUrl = URL.createObjectURL(compressedBlob);
        const link = document.createElement('a');
        link.href = downloadUrl;

        // Generate download filename
        const originalName = currentFile ? currentFile.name : 'file';
        const algorithm = analysisData && analysisData.predicted_algorithm
            ? analysisData.predicted_algorithm
            : 'compressed';
        link.download = originalName + '.' + algorithm + '.bin';

        document.body.appendChild(link);
        link.click();
        document.body.removeChild(link);

        showToast('Download started!', 'success');
    });

    // ==========================================
    // Utility Functions
    // ==========================================
    function formatFileSize(bytes) {
        if (bytes === 0) return '0 B';
        const units = ['B', 'KB', 'MB', 'GB', 'TB'];
        const k = 1024;
        const i = Math.floor(Math.log(bytes) / Math.log(k));
        const size = parseFloat((bytes / Math.pow(k, i)).toFixed(2));
        return size + ' ' + units[i];
    }

    function showToast(message, type) {
        type = type || 'info';
        const toast = document.createElement('div');
        toast.className = 'toast toast-' + type;

        let iconClass = 'fas fa-info-circle';
        if (type === 'error') iconClass = 'fas fa-exclamation-circle';
        if (type === 'success') iconClass = 'fas fa-check-circle';
        if (type === 'warning') iconClass = 'fas fa-exclamation-triangle';

        toast.innerHTML = '<i class="' + iconClass + '"></i>' +
            '<span class="toast-message">' + escapeHtml(message) + '</span>';

        toastContainer.appendChild(toast);

        // Auto remove after 4 seconds
        setTimeout(() => {
            toast.classList.add('removing');
            setTimeout(() => {
                if (toast.parentNode) {
                    toast.parentNode.removeChild(toast);
                }
            }, 300);
        }, 4000);
    }

    function escapeHtml(text) {
        const div = document.createElement('div');
        div.textContent = text;
        return div.innerHTML;
    }

    function smoothScrollTo(element) {
        setTimeout(() => {
            element.scrollIntoView({
                behavior: 'smooth',
                block: 'nearest'
            });
        }, 100);
    }

    function animateValue(element, start, end, duration) {
        const startTime = performance.now();
        const range = end - start;

        function update(currentTime) {
            const elapsed = currentTime - startTime;
            const progress = Math.min(elapsed / duration, 1);
            const eased = 1 - Math.pow(1 - progress, 3);
            const current = start + range * eased;
            element.textContent = Math.round(current);

            if (progress < 1) {
                requestAnimationFrame(update);
            }
        }

        requestAnimationFrame(update);
    }
});

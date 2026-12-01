/**
 * GEMS Progress Dashboard - Application Logic
 * Loads data from progress.json and renders interactive charts
 */

// Global state
let progressData = null;

// Initialize dashboard on page load
document.addEventListener('DOMContentLoaded', async () => {
    try {
        await loadProgressData();
        renderDashboard();
        startCountdown();
    } catch (error) {
        console.error('Failed to load dashboard:', error);
        showError('Failed to load progress data');
    }
});

// Load progress data from JSON
async function loadProgressData() {
    const response = await fetch('data/progress.json');
    if (!response.ok) {
        throw new Error(`HTTP error! status: ${response.status}`);
    }
    progressData = await response.json();
}

// Render entire dashboard
function renderDashboard() {
    renderScoreChart();
    renderComplementarityChart();
    renderExperimentLog();
    renderSubmissionsTable();
    renderMethodologyGrid();
}

// Countdown timer for deadline
function startCountdown() {
    const deadline = new Date(progressData.meta.deadline);
    const timeRemainingEl = document.getElementById('time-remaining');
    
    function updateCountdown() {
        const now = new Date();
        const diff = deadline - now;
        
        if (diff <= 0) {
            timeRemainingEl.textContent = 'Deadline passed';
            timeRemainingEl.style.color = 'var(--error)';
            return;
        }
        
        const days = Math.floor(diff / (1000 * 60 * 60 * 24));
        const hours = Math.floor((diff % (1000 * 60 * 60 * 24)) / (1000 * 60 * 60));
        const minutes = Math.floor((diff % (1000 * 60 * 60)) / (1000 * 60));
        
        timeRemainingEl.textContent = `${days}d ${hours}h ${minutes}m remaining`;
    }
    
    updateCountdown();
    setInterval(updateCountdown, 60000); // Update every minute
}

// Render score progression chart (pure SVG)
function renderScoreChart() {
    const chartContainer = document.getElementById('score-chart');
    
    // Get complete experiments with LOFO scores
    const experiments = progressData.experiments.filter(exp => 
        exp.status === 'complete' && exp.results && exp.results.spatial_lofo_mean
    );
    
    if (experiments.length === 0) {
        chartContainer.innerHTML = '<p style="color: var(--slate-500); text-align: center; padding: 2rem;">No complete experiments yet</p>';
        return;
    }
    
    const width = 1000;
    const height = 400;
    const margin = { top: 20, right: 20, bottom: 80, left: 60 };
    const chartWidth = width - margin.left - margin.right;
    const chartHeight = height - margin.top - margin.bottom;
    
    // Find max value for scale
    const maxValue = Math.max(
        ...experiments.map(e => e.results.spatial_lofo_mean || 0),
        ...experiments.map(e => e.results.spatial_raw_mean || 0),
        ...experiments.map(e => e.results.fault_lofo || 0)
    ) * 1.1;
    
    // Create SVG
    let svg = `<svg viewBox="0 0 ${width} ${height}" class="chart-svg">`;
    
    // Grid lines
    for (let i = 0; i <= 5; i++) {
        const y = margin.top + (chartHeight * i / 5);
        const value = (maxValue * (5 - i) / 5).toFixed(4);
        svg += `<line x1="${margin.left}" y1="${y}" x2="${width - margin.right}" y2="${y}" stroke="var(--slate-700)" stroke-width="1"/>`;
        svg += `<text x="${margin.left - 10}" y="${y + 4}" text-anchor="end" class="chart-axis-label">${value}</text>`;
    }
    
    // Calculate bar width and spacing
    const barGroupWidth = chartWidth / experiments.length;
    const barWidth = Math.min(barGroupWidth / 4, 30);
    const barSpacing = barWidth * 0.3;
    
    // Draw bars for each experiment
    experiments.forEach((exp, i) => {
        const x = margin.left + (i + 0.5) * barGroupWidth;
        
        // Raw score (blue)
        if (exp.results.spatial_raw_mean) {
            const barHeight = (exp.results.spatial_raw_mean / maxValue) * chartHeight;
            const y = margin.top + chartHeight - barHeight;
            svg += `<rect x="${x - barWidth * 1.5 - barSpacing}" y="${y}" width="${barWidth}" height="${barHeight}" fill="var(--topo-blue)" class="chart-bar" data-value="${exp.results.spatial_raw_mean.toFixed(4)}" data-label="Raw CV"/>`;
        }
        
        // LOFO score (amber)
        if (exp.results.spatial_lofo_mean) {
            const barHeight = (exp.results.spatial_lofo_mean / maxValue) * chartHeight;
            const y = margin.top + chartHeight - barHeight;
            svg += `<rect x="${x - barWidth * 0.5}" y="${y}" width="${barWidth}" height="${barHeight}" fill="var(--amber-500)" class="chart-bar" data-value="${exp.results.spatial_lofo_mean.toFixed(4)}" data-label="LOFO CV"/>`;
            
            // Value label on top
            svg += `<text x="${x}" y="${y - 5}" text-anchor="middle" class="chart-value">${exp.results.spatial_lofo_mean.toFixed(4)}</text>`;
        }
        
        // Fault-view LOFO (teal)
        if (exp.results.fault_lofo) {
            const barHeight = (exp.results.fault_lofo / maxValue) * chartHeight;
            const y = margin.top + chartHeight - barHeight;
            svg += `<rect x="${x + barWidth * 0.5 + barSpacing}" y="${y}" width="${barWidth}" height="${barHeight}" fill="var(--topo-teal)" class="chart-bar" data-value="${exp.results.fault_lofo.toFixed(4)}" data-label="Fault CV"/>`;
        }
        
        // X-axis label (experiment name)
        const label = exp.name.length > 20 ? exp.id : exp.name;
        svg += `<text x="${x}" y="${height - margin.bottom + 20}" text-anchor="end" transform="rotate(-45 ${x} ${height - margin.bottom + 20})" class="chart-label">${label}</text>`;
    });
    
    // Y-axis label
    svg += `<text x="${margin.left / 2}" y="${height / 2}" text-anchor="middle" transform="rotate(-90 ${margin.left / 2} ${height / 2})" class="chart-axis-label" style="font-size: 13px; font-weight: 600;">IoU Score</text>`;
    
    svg += '</svg>';
    
    chartContainer.innerHTML = svg;
}

// Render complementarity chart showing per-fold performance
function renderComplementarityChart() {
    const chartContainer = document.getElementById('complementarity-chart');
    
    // Get the two main models and their ensemble
    const r18e20 = progressData.experiments.find(e => e.id === 'r18e20');
    const r18e20dt = progressData.experiments.find(e => e.id === 'r18e20dt');
    const ensemble = progressData.experiments.find(e => e.id === 'ens_r18_r18dt_mean');
    
    if (!r18e20 || !r18e20dt || !ensemble) {
        chartContainer.innerHTML = '<p style="color: var(--slate-500); text-align: center; padding: 2rem;">Complementarity data not available</p>';
        return;
    }
    
    const width = 1000;
    const height = 400;
    const margin = { top: 20, right: 20, bottom: 60, left: 60 };
    const chartWidth = width - margin.left - margin.right;
    const chartHeight = height - margin.top - margin.bottom;
    
    // Get max value for scale
    const allValues = [
        ...r18e20.folds.map(f => f.lofo),
        ...r18e20dt.folds.map(f => f.lofo),
        ...ensemble.folds.map(f => f.lofo)
    ];
    const maxValue = Math.max(...allValues) * 1.1;
    
    // Create SVG
    let svg = `<svg viewBox="0 0 ${width} ${height}" class="chart-svg">`;
    
    // Grid lines
    for (let i = 0; i <= 5; i++) {
        const y = margin.top + (chartHeight * i / 5);
        const value = (maxValue * (5 - i) / 5).toFixed(4);
        svg += `<line x1="${margin.left}" y1="${y}" x2="${width - margin.right}" y2="${y}" stroke="var(--slate-700)" stroke-width="1"/>`;
        svg += `<text x="${margin.left - 10}" y="${y + 4}" text-anchor="end" class="chart-axis-label">${value}</text>`;
    }
    
    // Draw lines connecting points
    const foldCount = r18e20.folds.length;
    const xStep = chartWidth / (foldCount - 1);
    
    // Helper to get y coordinate
    const getY = (value) => margin.top + chartHeight - (value / maxValue) * chartHeight;
    
    // Draw lines for each model
    const models = [
        { data: r18e20.folds, color: 'var(--topo-blue)', label: 'r18e20' },
        { data: r18e20dt.folds, color: 'var(--terracotta-500)', label: 'r18e20dt' },
        { data: ensemble.folds, color: 'var(--amber-500)', label: 'Ensemble' }
    ];
    
    models.forEach(model => {
        let path = `M ${margin.left} ${getY(model.data[0].lofo)}`;
        for (let i = 1; i < model.data.length; i++) {
            const x = margin.left + i * xStep;
            const y = getY(model.data[i].lofo);
            path += ` L ${x} ${y}`;
        }
        svg += `<path d="${path}" stroke="${model.color}" stroke-width="3" fill="none" stroke-linecap="round" stroke-linejoin="round"/>`;
        
        // Draw points
        model.data.forEach((fold, i) => {
            const x = margin.left + i * xStep;
            const y = getY(fold.lofo);
            svg += `<circle cx="${x}" cy="${y}" r="5" fill="${model.color}" stroke="var(--slate-900)" stroke-width="2" class="chart-bar"/>`;
            
            // Value labels for ensemble (best model)
            if (model.label === 'Ensemble') {
                svg += `<text x="${x}" y="${y - 12}" text-anchor="middle" class="chart-value" style="fill: var(--amber-300);">${fold.lofo.toFixed(4)}</text>`;
            }
        });
    });
    
    // X-axis labels (fold numbers)
    for (let i = 0; i < foldCount; i++) {
        const x = margin.left + i * xStep;
        svg += `<text x="${x}" y="${height - margin.bottom + 20}" text-anchor="middle" class="chart-label">Fold ${i}</text>`;
    }
    
    // Y-axis label
    svg += `<text x="${margin.left / 2}" y="${height / 2}" text-anchor="middle" transform="rotate(-90 ${margin.left / 2} ${height / 2})" class="chart-axis-label" style="font-size: 13px; font-weight: 600;">LOFO IoU Score</text>`;
    
    // Legend
    const legendX = width - margin.right - 150;
    const legendY = margin.top + 20;
    models.forEach((model, i) => {
        const y = legendY + i * 25;
        svg += `<rect x="${legendX}" y="${y}" width="20" height="12" fill="${model.color}" rx="2"/>`;
        svg += `<text x="${legendX + 30}" y="${y + 10}" class="chart-label">${model.label}</text>`;
    });
    
    svg += '</svg>';
    
    chartContainer.innerHTML = svg;
}

// Render experiment log
function renderExperimentLog() {
    const logContainer = document.getElementById('experiment-log');
    
    // Group experiments by wave/date
    const sortedExperiments = [...progressData.experiments].sort((a, b) => {
        // Sort by date (newest first), then by status priority
        const dateA = new Date(a.date);
        const dateB = new Date(b.date);
        if (dateB - dateA !== 0) return dateB - dateA;
        
        const statusOrder = { complete: 0, in_progress: 1, launching: 2, stopped: 3, rejected: 4, baseline: 5 };
        return (statusOrder[a.status] || 999) - (statusOrder[b.status] || 999);
    });
    
    logContainer.innerHTML = sortedExperiments.map(exp => {
        let html = `<div class="experiment-card">`;
        
        // Header
        html += `<div class="experiment-header">`;
        html += `<div class="experiment-title">${exp.name}</div>`;
        html += `<div class="experiment-status ${exp.status}">${exp.status.replace('_', ' ')}</div>`;
        html += `</div>`;
        
        // Meta information
        html += `<div class="experiment-meta">`;
        html += `<div class="experiment-meta-item">📅 ${exp.date}</div>`;
        if (exp.architecture) html += `<div class="experiment-meta-item">🏗️ ${exp.architecture}</div>`;
        if (exp.epochs) html += `<div class="experiment-meta-item">🔄 ${exp.epochs} epochs</div>`;
        if (exp.loss) html += `<div class="experiment-meta-item">📊 ${exp.loss}${exp.lossParams ? ` (${exp.lossParams})` : ''}</div>`;
        if (exp.hardware) html += `<div class="experiment-meta-item">💻 ${exp.hardware}</div>`;
        if (exp.wave) html += `<div class="experiment-meta-item">🌊 Wave ${exp.wave}</div>`;
        if (exp.prs && exp.prs.length > 0) html += `<div class="experiment-meta-item">🔗 PRs: ${exp.prs.join(', ')}</div>`;
        html += `</div>`;
        
        // Results
        if (exp.results && Object.keys(exp.results).length > 0) {
            html += `<div class="experiment-results">`;
            Object.entries(exp.results).forEach(([key, value]) => {
                if (typeof value === 'number') {
                    const label = key.replace(/_/g, ' ').replace(/\b\w/g, l => l.toUpperCase());
                    html += `<div class="result-item">`;
                    html += `<div class="result-label">${label}</div>`;
                    html += `<div class="result-value">${value.toFixed(4)}</div>`;
                    html += `</div>`;
                }
            });
            html += `</div>`;
        }
        
        // Fold results
        if (exp.folds && exp.folds.length > 0) {
            html += `<div class="fold-results">`;
            exp.folds.forEach(fold => {
                let foldText = `Fold ${fold.fold}:`;
                if (fold.raw) foldText += ` raw=${fold.raw.toFixed(4)}`;
                if (fold.lofo) foldText += ` lofo=${fold.lofo.toFixed(4)}`;
                html += `<div class="fold-chip">${foldText}</div>`;
            });
            html += `</div>`;
        }
        
        // Notes or rejection reason
        if (exp.notes || exp.reason || exp.bugFix) {
            html += `<div class="experiment-notes">`;
            if (exp.bugFix) html += `🐛 Bug Fix: ${exp.bugFix}<br>`;
            if (exp.reason) html += `⚠️ ${exp.reason}<br>`;
            if (exp.notes) html += `💡 ${exp.notes}`;
            html += `</div>`;
        }
        
        html += `</div>`;
        return html;
    }).join('');
}

// Render submissions table
function renderSubmissionsTable() {
    const tbody = document.querySelector('#submissions-table tbody');
    
    tbody.innerHTML = progressData.submissions.map(sub => {
        return `<tr>
            <td>
                <code>${sub.filename}</code>
                ${sub.recommended ? '<span class="recommended-badge">★ Recommended</span>' : ''}
            </td>
            <td class="hash-cell" title="${sub.sha256}">${sub.sha256}</td>
            <td>${sub.threshold !== null ? sub.threshold.toFixed(4) : '—'}</td>
            <td>${sub.positiveFraction !== null ? sub.positiveFraction.toFixed(2) + '%' : '—'}</td>
            <td class="validator-ok">✓ ${sub.validatorStatus}</td>
            <td>Window ${sub.window}</td>
        </tr>`;
    }).join('');
}

// Render methodology grid
function renderMethodologyGrid() {
    const grid = document.getElementById('methodology-grid');
    
    grid.innerHTML = progressData.methodology.map(item => {
        return `<div class="methodology-card">
            <div class="methodology-title">${item.title}</div>
            <div class="methodology-description">${item.description}</div>
        </div>`;
    }).join('');
}

// Error display
function showError(message) {
    const container = document.querySelector('.container');
    container.innerHTML = `
        <div style="text-align: center; padding: 4rem; color: var(--error);">
            <h2>⚠️ Error</h2>
            <p>${message}</p>
        </div>
    `;
}

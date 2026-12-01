/**
 * GEMS Concept Atlas - Interactive Application
 * Renders force-directed graph and handles all interactions
 */

// State
let selectedNode = null;
let highlightWinningPath = false;
let currentFilters = {
    cluster: 'all',
    status: 'all'
};

// Colors for clusters
const clusterColors = {
    metric: '#3b82f6',
    physics: '#14b8a6',
    architecture: '#ea580c',
    training: '#f59e0b',
    inference: '#8b5cf6',
    moonshot: '#ec4899',
    diagnostics: '#10b981',
    'structural-thinning': '#be123c',
    frontier: '#0369a1'
};

const clusterMeta = {
    metric: 'Metric & Validation',
    physics: 'Input Physics',
    architecture: 'Model Architectures',
    training: 'Losses & Training',
    inference: 'Inference & Post-Processing',
    moonshot: 'Moonshots & Frontier',
    diagnostics: 'Remote-Sensing Diagnostics',
    'structural-thinning': 'Structural Setting, Robust Breaks & Ridge Thinning',
    frontier: 'Frontier External Data & 1-px Topology'
};

const clusterOrder = [
    'metric',
    'physics',
    'architecture',
    'training',
    'inference',
    'moonshot',
    'diagnostics',
    'structural-thinning',
    'frontier'
];

// Colors for status badges
const statusColors = {
    'proven-win': '#22c55e',
    'training-now': '#f59e0b',
    'built-ready': '#3b82f6',
    'moonshot': '#14b8a6',
    'ruled-out': '#ef4444',
    verified: '#7dd3fc',
    active: '#fdba74',
    'in-progress': '#fde047',
    guardrail: '#d8b4fe'
};

const statusLabels = {
    'proven-win': 'Proven Win',
    'training-now': 'Training Now',
    'built-ready': 'Built & Ready',
    'moonshot': 'Moonshot',
    'ruled-out': 'Ruled Out',
    verified: 'Verified',
    active: 'Active',
    'in-progress': 'In Progress',
    guardrail: 'Guardrail'
};

// Graph layout: radial clusters around center
function computeLayout() {
    const layout = [];
    const centerX = 580;
    const centerY = 530;
    const radius = 360;
    
    // Central node
    layout.push({
        ...conceptsData.center,
        x: centerX,
        y: centerY
    });
    
    // Group concepts by cluster
    const clusters = {};
    clusterOrder.forEach(name => {
        clusters[name] = [];
    });
    
    conceptsData.concepts.forEach(concept => {
        clusters[concept.cluster].push(concept);
    });
    
    // Arrange clusters in a circle
    const angleStep = (2 * Math.PI) / clusterOrder.length;
    
    clusterOrder.forEach((clusterName, clusterIndex) => {
        const clusterAngle = clusterIndex * angleStep - Math.PI / 2; // Start at top
        const clusterCenterX = centerX + Math.cos(clusterAngle) * radius;
        const clusterCenterY = centerY + Math.sin(clusterAngle) * radius;
        
        const clusterConcepts = clusters[clusterName];
        const clusterRadius = 56 + clusterConcepts.length * 4;
        const conceptAngleStep = (2 * Math.PI) / clusterConcepts.length;
        
        clusterConcepts.forEach((concept, conceptIndex) => {
            const conceptAngle = conceptIndex * conceptAngleStep;
            const x = clusterCenterX + Math.cos(conceptAngle) * clusterRadius;
            const y = clusterCenterY + Math.sin(conceptAngle) * clusterRadius;
            
            layout.push({
                ...concept,
                x: x,
                y: y
            });
        });
    });
    
    return layout;
}

// Render the concept graph
function renderGraph() {
    const svg = document.getElementById('concept-graph-svg');
    const layout = computeLayout();
    
    // Build node lookup
    const nodeMap = {};
    layout.forEach(node => {
        nodeMap[node.id] = node;
    });
    
    // Filter nodes
    const visibleNodes = layout.filter(node => {
        if (currentFilters.cluster !== 'all' && node.cluster !== currentFilters.cluster) return false;
        if (currentFilters.status !== 'all' && node.status !== currentFilters.status) return false;
        return true;
    });
    
    // Build edges
    const edges = [];
    conceptsData.concepts.forEach(concept => {
        if (concept.connectedTo) {
            concept.connectedTo.forEach(targetId => {
                const source = nodeMap[concept.id];
                const target = nodeMap[targetId];
                if (source && target) {
                    edges.push({ source, target, sourceId: concept.id, targetId });
                }
            });
        }
    });
    
    // Filter edges to only visible nodes
    const visibleNodeIds = new Set(visibleNodes.map(n => n.id));
    const visibleEdges = edges.filter(e => 
        visibleNodeIds.has(e.sourceId) && visibleNodeIds.has(e.targetId)
    );
    
    // Clear and rebuild SVG
    svg.innerHTML = '';
    svg.setAttribute('viewBox', '0 0 1200 1080');
    
    // Draw edges first (behind nodes)
    visibleEdges.forEach(edge => {
        const isWinningEdge = highlightWinningPath && 
            winningPath.includes(edge.sourceId) && 
            winningPath.includes(edge.targetId);
        
        const line = document.createElementNS('http://www.w3.org/2000/svg', 'line');
        line.setAttribute('x1', edge.source.x);
        line.setAttribute('y1', edge.source.y);
        line.setAttribute('x2', edge.target.x);
        line.setAttribute('y2', edge.target.y);
        line.setAttribute('stroke', isWinningEdge ? '#f59e0b' : '#3d4759');
        line.setAttribute('stroke-width', isWinningEdge ? '3' : '1.5');
        line.setAttribute('opacity', isWinningEdge ? '0.9' : '0.4');
        line.classList.add('edge-line');
        line.dataset.sourceId = edge.sourceId;
        line.dataset.targetId = edge.targetId;
        svg.appendChild(line);
    });
    
    // Draw nodes
    visibleNodes.forEach(node => {
        const isWinningNode = highlightWinningPath && winningPath.includes(node.id);
        const isCenter = node.id === 'distance-tversky';
        const nodeRadius = isCenter ? 50 : 35;
        
        // Node group
        const g = document.createElementNS('http://www.w3.org/2000/svg', 'g');
        g.classList.add('node-group');
        g.dataset.nodeId = node.id;
        
        // Outer glow for winning path
        if (isWinningNode) {
            const glow = document.createElementNS('http://www.w3.org/2000/svg', 'circle');
            glow.setAttribute('cx', node.x);
            glow.setAttribute('cy', node.y);
            glow.setAttribute('r', nodeRadius + 8);
            glow.setAttribute('fill', 'none');
            glow.setAttribute('stroke', '#f59e0b');
            glow.setAttribute('stroke-width', '3');
            glow.setAttribute('opacity', '0.6');
            g.appendChild(glow);
        }
        
        // Node circle
        const circle = document.createElementNS('http://www.w3.org/2000/svg', 'circle');
        circle.setAttribute('cx', node.x);
        circle.setAttribute('cy', node.y);
        circle.setAttribute('r', nodeRadius);
        circle.setAttribute('fill', clusterColors[node.cluster]);
        circle.setAttribute('stroke', isCenter ? '#f59e0b' : '#1a1f28');
        circle.setAttribute('stroke-width', isCenter ? '4' : '2');
        circle.classList.add('node-circle');
        circle.dataset.nodeId = node.id;
        g.appendChild(circle);
        
        // Node label (multi-line)
        const lines = node.label.split('\n');
        lines.forEach((line, i) => {
            const text = document.createElementNS('http://www.w3.org/2000/svg', 'text');
            text.setAttribute('x', node.x);
            text.setAttribute('y', node.y - (lines.length - 1) * 5 + i * 12);
            text.setAttribute('text-anchor', 'middle');
            text.setAttribute('dominant-baseline', 'middle');
            text.setAttribute('fill', 'white');
            text.classList.add('node-label');
            text.textContent = line;
            g.appendChild(text);
        });
        
        // Status badge (small text below)
        const badge = document.createElementNS('http://www.w3.org/2000/svg', 'text');
        badge.setAttribute('x', node.x);
        badge.setAttribute('y', node.y + nodeRadius + 12);
        badge.setAttribute('text-anchor', 'middle');
        badge.setAttribute('fill', statusColors[node.status]);
        badge.classList.add('status-badge-node');
        badge.textContent = statusLabels[node.status];
        g.appendChild(badge);
        
        // Click handler
        circle.addEventListener('click', () => openInspector(node));
        
        // Hover handler
        g.addEventListener('mouseenter', () => highlightNode(node.id, true));
        g.addEventListener('mouseleave', () => highlightNode(node.id, false));
        
        svg.appendChild(g);
    });
}

// Highlight node and its connections
function highlightNode(nodeId, highlight) {
    if (highlightWinningPath) return; // Don't interfere with winning path highlight
    
    const concept = conceptsData.concepts.find(c => c.id === nodeId) || conceptsData.center;
    const connectedIds = new Set([nodeId]);
    
    if (concept.connectedTo) {
        concept.connectedTo.forEach(id => connectedIds.add(id));
    }
    
    // Find concepts that connect TO this node
    conceptsData.concepts.forEach(c => {
        if (c.connectedTo && c.connectedTo.includes(nodeId)) {
            connectedIds.add(c.id);
        }
    });
    
    // Dim non-connected nodes and edges
    const allNodes = document.querySelectorAll('.node-group');
    const allEdges = document.querySelectorAll('.edge-line');
    
    allNodes.forEach(node => {
        const id = node.dataset.nodeId;
        if (highlight) {
            node.style.opacity = connectedIds.has(id) ? '1' : '0.2';
        } else {
            node.style.opacity = '1';
        }
    });
    
    allEdges.forEach(edge => {
        const sourceId = edge.dataset.sourceId;
        const targetId = edge.dataset.targetId;
        if (highlight) {
            const isConnected = (connectedIds.has(sourceId) && connectedIds.has(targetId));
            edge.style.opacity = isConnected ? '0.9' : '0.1';
            edge.style.strokeWidth = isConnected ? '3' : '1.5';
        } else {
            edge.style.opacity = '0.4';
            edge.style.strokeWidth = '1.5';
        }
    });
}

// Open inspector panel
function openInspector(node) {
    selectedNode = node;
    const panel = document.getElementById('inspector-panel');
    
    document.getElementById('inspector-title').textContent = node.label.replace(/\n/g, ' ');
    
    const statusBadge = document.getElementById('inspector-status');
    statusBadge.textContent = statusLabels[node.status];
    statusBadge.className = 'inspector-status status-' + node.status;
    
    document.getElementById('inspector-intuition').textContent = node.intuition || 'N/A';
    document.getElementById('inspector-connection').textContent = node.connection || 'N/A';
    document.getElementById('inspector-evidence').innerHTML = `
        <strong>Evidence:</strong> ${node.evidence || 'N/A'}<br>
        <strong>Reference:</strong> <a href="https://github.com/Svyable/GEMS-CONTEST/blob/main/${node.reference}" target="_blank">${node.reference}</a>
    `;
    
    // Connected concepts (clickable)
    const connectionsDiv = document.getElementById('inspector-connections');
    connectionsDiv.innerHTML = '';
    if (node.connectedTo && node.connectedTo.length > 0) {
        node.connectedTo.forEach(connectedId => {
            const connectedConcept = conceptsData.concepts.find(c => c.id === connectedId) || conceptsData.center;
            const link = document.createElement('div');
            link.className = 'connection-link';
            link.textContent = connectedConcept.label.replace(/\n/g, ' ');
            link.addEventListener('click', () => {
                openInspector(connectedConcept);
                scrollToNode(connectedId);
            });
            connectionsDiv.appendChild(link);
        });
    } else {
        connectionsDiv.textContent = 'None';
    }
    
    panel.classList.add('visible');
}

// Close inspector
document.getElementById('inspector-close').addEventListener('click', () => {
    document.getElementById('inspector-panel').classList.remove('visible');
    selectedNode = null;
});

// Scroll to node (smooth animation)
function scrollToNode(nodeId) {
    // Simple visual feedback - in a real implementation, could pan/zoom SVG
    const nodes = document.querySelectorAll('.node-group');
    nodes.forEach(node => {
        if (node.dataset.nodeId === nodeId) {
            node.style.transform = 'scale(1.2)';
            setTimeout(() => {
                node.style.transform = 'scale(1)';
            }, 500);
        }
    });
}

// Render glossary
function renderGlossary() {
    const grid = document.getElementById('glossary-grid');
    const searchTerm = document.getElementById('glossary-search-input').value.toLowerCase();
    const clusterFilter = document.getElementById('glossary-filter-cluster').value;
    const statusFilter = document.getElementById('glossary-filter-status').value;
    
    // Filter concepts
    const filteredConcepts = conceptsData.concepts.filter(concept => {
        // Search filter
        if (searchTerm) {
            const searchIn = `${concept.label} ${concept.intuition} ${concept.connection} ${concept.evidence}`.toLowerCase();
            if (!searchIn.includes(searchTerm)) return false;
        }
        // Cluster filter
        if (clusterFilter !== 'all' && concept.cluster !== clusterFilter) return false;
        // Status filter
        if (statusFilter !== 'all' && concept.status !== statusFilter) return false;
        return true;
    });
    
    // Render cards
    grid.innerHTML = filteredConcepts.map(concept => {
        const clusterName = clusterMeta[concept.cluster] || concept.cluster;
        
        return `
            <div class="glossary-card" data-node-id="${concept.id}">
                <div class="glossary-card-header">
                    <div class="glossary-title">${concept.label.replace(/\n/g, ' ')}</div>
                    <div class="glossary-pills">
                        <div class="glossary-pill status-${concept.status}">${statusLabels[concept.status]}</div>
                    </div>
                </div>
                <div class="glossary-definition">${concept.intuition}</div>
                <div class="glossary-why">
                    <div class="glossary-why-title">Why it matters for GEMS</div>
                    <div class="glossary-why-text">${concept.connection}</div>
                </div>
                <div class="glossary-reference">
                    <strong>Evidence:</strong> ${concept.evidence}<br>
                    <strong>Reference:</strong> <a href="https://github.com/Svyable/GEMS-CONTEST/blob/main/${concept.reference}" target="_blank">${concept.reference}</a>
                </div>
                <button class="view-on-map-btn" onclick="viewOnMap('${concept.id}')">View on Map ↑</button>
            </div>
        `;
    }).join('');
}

// View on map from glossary
window.viewOnMap = function(nodeId) {
    // Scroll to graph
    document.querySelector('.graph-container').scrollIntoView({ behavior: 'smooth' });
    
    // Open inspector for this node
    setTimeout(() => {
        const concept = conceptsData.concepts.find(c => c.id === nodeId);
        if (concept) {
            openInspector(concept);
            scrollToNode(nodeId);
        }
    }, 500);
};

// Filter handlers
document.getElementById('filter-cluster').addEventListener('change', (e) => {
    currentFilters.cluster = e.target.value;
    renderGraph();
});

document.getElementById('filter-status').addEventListener('change', (e) => {
    currentFilters.status = e.target.value;
    renderGraph();
});

document.getElementById('btn-highlight-winning').addEventListener('click', () => {
    highlightWinningPath = !highlightWinningPath;
    document.getElementById('btn-highlight-winning').classList.toggle('active');
    renderGraph();
});

document.getElementById('btn-reset-view').addEventListener('click', () => {
    currentFilters = { cluster: 'all', status: 'all' };
    highlightWinningPath = false;
    document.getElementById('filter-cluster').value = 'all';
    document.getElementById('filter-status').value = 'all';
    document.getElementById('btn-highlight-winning').classList.remove('active');
    renderGraph();
});

// Glossary search and filters
document.getElementById('glossary-search-input').addEventListener('input', renderGlossary);
document.getElementById('glossary-filter-cluster').addEventListener('change', renderGlossary);
document.getElementById('glossary-filter-status').addEventListener('change', renderGlossary);

function renderClusterLegend() {
    const legend = document.getElementById('cluster-legend');
    if (!legend) return;

    const counts = {};
    clusterOrder.forEach(name => {
        counts[name] = 0;
    });
    conceptsData.concepts.forEach(concept => {
        counts[concept.cluster] = (counts[concept.cluster] || 0) + 1;
    });
    if (conceptsData.center && counts[conceptsData.center.cluster] !== undefined) {
        counts[conceptsData.center.cluster] += 1;
    }

    legend.innerHTML = clusterOrder.map(name => {
        const swatch = clusterColors[name] || '#94a3b8';
        const count = counts[name] || 0;
        return `<div class="cluster-legend-item"><span class="cluster-swatch" style="background:${swatch}"></span><span>${clusterMeta[name]} (${count})</span></div>`;
    }).join('');
}

// Initialize
document.addEventListener('DOMContentLoaded', () => {
    renderClusterLegend();
    renderGraph();
    renderGlossary();
});

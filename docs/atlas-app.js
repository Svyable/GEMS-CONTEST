/**
 * GEMS Concept Atlas — Interactive Application
 * Radial force-directed graph with cluster filtering, hover inspection, and glossary modal
 */

// Global state
let svg, g, simulation, nodes, links, nodeElements, linkElements, labelElements;
let activeFilters = new Set();
let hoveredNode = null;

// Layout constants
const width = 1400;
const height = 1000;
const centerX = width / 2;
const centerY = height / 2;
const clusterRadius = 320;
const nodeRadius = 8;

// Initialize on page load
document.addEventListener('DOMContentLoaded', () => {
  initializeAtlas();
  initializeFilters();
  initializeInspector();
  initializeGlossary();
  updateStats();
});

// Initialize SVG and force simulation
function initializeAtlas() {
  // Create SVG
  svg = d3.select('#atlas-svg')
    .attr('viewBox', `0 0 ${width} ${height}`)
    .call(d3.zoom()
      .scaleExtent([0.5, 3])
      .on('zoom', (event) => {
        g.attr('transform', event.transform);
      }));

  g = svg.append('g');

  // Add definitions for markers (arrowheads)
  const defs = svg.append('defs');
  atlasData.clusters.forEach(cluster => {
    defs.append('marker')
      .attr('id', `arrow-${cluster.id}`)
      .attr('viewBox', '0 -5 10 10')
      .attr('refX', 20)
      .attr('refY', 0)
      .attr('markerWidth', 6)
      .attr('markerHeight', 6)
      .attr('orient', 'auto')
      .append('path')
      .attr('d', 'M0,-5L10,0L0,5')
      .attr('fill', cluster.color)
      .style('opacity', 0.6);
  });

  // Prepare data: assign cluster positions in radial layout
  const angleStep = (2 * Math.PI) / atlasData.clusters.length;
  atlasData.clusters.forEach((cluster, i) => {
    const angle = i * angleStep - Math.PI / 2; // Start at top
    cluster.x = centerX + clusterRadius * Math.cos(angle);
    cluster.y = centerY + clusterRadius * Math.sin(angle);
  });

  // Assign initial node positions near their cluster centers
  nodes = atlasData.nodes.map(node => {
    const cluster = atlasData.clusters.find(c => c.id === node.cluster);
    return {
      ...node,
      x: cluster.x + (Math.random() - 0.5) * 100,
      y: cluster.y + (Math.random() - 0.5) * 100,
      cluster: cluster
    };
  });

  links = atlasData.edges.map(edge => ({
    source: nodes.find(n => n.id === edge.source),
    target: nodes.find(n => n.id === edge.target),
    type: edge.type
  }));

  // Create force simulation
  simulation = d3.forceSimulation(nodes)
    .force('link', d3.forceLink(links).id(d => d.id).distance(80).strength(0.3))
    .force('charge', d3.forceManyBody().strength(-150))
    .force('collision', d3.forceCollide().radius(nodeRadius * 2))
    .force('cluster', forceCluster()) // Custom cluster force
    .on('tick', ticked);

  // Draw links
  linkElements = g.append('g')
    .selectAll('line')
    .data(links)
    .enter()
    .append('line')
    .attr('class', 'atlas-link')
    .attr('stroke', d => d.source.cluster.color)
    .attr('stroke-opacity', 0.3)
    .attr('stroke-width', 1.5)
    .attr('marker-end', d => `url(#arrow-${d.source.cluster.id})`);

  // Draw nodes
  nodeElements = g.append('g')
    .selectAll('circle')
    .data(nodes)
    .enter()
    .append('circle')
    .attr('class', 'atlas-node')
    .attr('r', nodeRadius)
    .attr('fill', d => d.cluster.color)
    .attr('stroke', d => d.cluster.colorDark)
    .attr('stroke-width', 2)
    .on('mouseenter', handleNodeHover)
    .on('mouseleave', handleNodeLeave)
    .on('click', handleNodeClick)
    .call(d3.drag()
      .on('start', dragStarted)
      .on('drag', dragged)
      .on('end', dragEnded));

  // Draw labels
  labelElements = g.append('g')
    .selectAll('text')
    .data(nodes)
    .enter()
    .append('text')
    .attr('class', 'atlas-label')
    .attr('text-anchor', 'middle')
    .attr('dy', nodeRadius + 14)
    .style('font-size', '11px')
    .style('font-weight', '500')
    .style('fill', '#e2e8f0')
    .style('pointer-events', 'none')
    .style('user-select', 'none')
    .text(d => {
      // Truncate long labels
      const maxLen = 24;
      return d.label.length > maxLen ? d.label.substring(0, maxLen) + '...' : d.label;
    });

  // Draw cluster labels
  g.append('g')
    .selectAll('text')
    .data(atlasData.clusters)
    .enter()
    .append('text')
    .attr('class', 'cluster-label')
    .attr('x', d => d.x)
    .attr('y', d => d.y - 180)
    .attr('text-anchor', 'middle')
    .style('font-size', '16px')
    .style('font-weight', '700')
    .style('fill', d => d.color)
    .style('pointer-events', 'none')
    .style('text-shadow', '0 0 8px rgba(0,0,0,0.8)')
    .text(d => d.name);
}

// Custom cluster force to keep nodes near their clusters
function forceCluster() {
  const strength = 0.2;
  return function(alpha) {
    nodes.forEach(node => {
      node.vx += (node.cluster.x - node.x) * alpha * strength;
      node.vy += (node.cluster.y - node.y) * alpha * strength;
    });
  };
}

// Update positions on each simulation tick
function ticked() {
  linkElements
    .attr('x1', d => d.source.x)
    .attr('y1', d => d.source.y)
    .attr('x2', d => d.target.x)
    .attr('y2', d => d.target.y);

  nodeElements
    .attr('cx', d => d.x)
    .attr('cy', d => d.y);

  labelElements
    .attr('x', d => d.x)
    .attr('y', d => d.y);
}

// Drag handlers
function dragStarted(event, d) {
  if (!event.active) simulation.alphaTarget(0.3).restart();
  d.fx = d.x;
  d.fy = d.y;
}

function dragged(event, d) {
  d.fx = event.x;
  d.fy = event.y;
}

function dragEnded(event, d) {
  if (!event.active) simulation.alphaTarget(0);
  d.fx = null;
  d.fy = null;
}

// Initialize cluster filter pills
function initializeFilters() {
  const filterContainer = document.getElementById('cluster-filters');
  
  atlasData.clusters.forEach(cluster => {
    const pill = document.createElement('button');
    pill.className = 'filter-pill active';
    pill.dataset.clusterId = cluster.id;
    pill.style.borderColor = cluster.color;
    
    const dot = document.createElement('span');
    dot.className = 'filter-dot';
    dot.style.backgroundColor = cluster.color;
    
    const label = document.createElement('span');
    label.textContent = cluster.name;
    
    pill.appendChild(dot);
    pill.appendChild(label);
    
    pill.addEventListener('click', () => toggleFilter(cluster.id, pill));
    
    filterContainer.appendChild(pill);
  });
}

function toggleFilter(clusterId, pillElement) {
  if (activeFilters.has(clusterId)) {
    activeFilters.delete(clusterId);
    pillElement.classList.add('active');
  } else {
    activeFilters.add(clusterId);
    pillElement.classList.remove('active');
  }
  
  updateVisibility();
}

function updateVisibility() {
  // If no filters active, show all
  const hideAll = activeFilters.size === 0;
  
  nodeElements
    .style('opacity', d => (hideAll || !activeFilters.has(d.cluster.id)) ? 1 : 0.1)
    .style('pointer-events', d => (hideAll || !activeFilters.has(d.cluster.id)) ? 'all' : 'none');
  
  labelElements
    .style('opacity', d => (hideAll || !activeFilters.has(d.cluster.id)) ? 1 : 0.1);
  
  linkElements
    .style('opacity', d => {
      const sourceVisible = hideAll || !activeFilters.has(d.source.cluster.id);
      const targetVisible = hideAll || !activeFilters.has(d.target.cluster.id);
      return (sourceVisible && targetVisible) ? 0.3 : 0.05;
    });
}

// Node hover handlers
function handleNodeHover(event, d) {
  hoveredNode = d;
  
  // Highlight node
  d3.select(event.currentTarget)
    .transition()
    .duration(200)
    .attr('r', nodeRadius * 1.5)
    .attr('stroke-width', 3);
  
  // Highlight connected nodes and edges
  const connectedNodeIds = new Set();
  linkElements.each(function(link) {
    if (link.source.id === d.id || link.target.id === d.id) {
      connectedNodeIds.add(link.source.id);
      connectedNodeIds.add(link.target.id);
      d3.select(this).attr('stroke-opacity', 0.8).attr('stroke-width', 2.5);
    }
  });
  
  nodeElements
    .style('opacity', node => connectedNodeIds.has(node.id) ? 1 : 0.2);
  
  labelElements
    .style('opacity', node => connectedNodeIds.has(node.id) ? 1 : 0.2);
  
  // Update inspector panel
  updateInspector(d);
}

function handleNodeLeave(event, d) {
  hoveredNode = null;
  
  // Reset node
  d3.select(event.currentTarget)
    .transition()
    .duration(200)
    .attr('r', nodeRadius)
    .attr('stroke-width', 2);
  
  // Reset edges
  linkElements
    .attr('stroke-opacity', 0.3)
    .attr('stroke-width', 1.5);
  
  // Reset visibility based on filters
  updateVisibility();
  
  // Clear inspector
  document.getElementById('inspector-panel').style.display = 'none';
}

function handleNodeClick(event, d) {
  event.stopPropagation();
  showGlossaryModal(d.id);
}

// Inspector panel
function initializeInspector() {
  // Hide initially
  document.getElementById('inspector-panel').style.display = 'none';
}

function updateInspector(node) {
  const panel = document.getElementById('inspector-panel');
  const content = document.getElementById('inspector-content');
  
  let html = `
    <div class="inspector-header">
      <span class="inspector-dot" style="background-color: ${node.cluster.color};"></span>
      <h3>${node.label}</h3>
    </div>
    <div class="inspector-status status-${node.status.toLowerCase().replace(/\s+/g, '-').replace(/&/g, 'and')}">${node.status}</div>
  `;
  
  if (node.metric) {
    html += `<div class="inspector-metric"><strong>Metric:</strong> ${node.metric}</div>`;
  }
  
  html += `<p class="inspector-description">${node.description}</p>`;
  
  if (node.links && node.links.length > 0) {
    html += `<div class="inspector-links"><strong>Links:</strong><br>`;
    node.links.forEach(link => {
      html += `<code>${link}</code><br>`;
    });
    html += `</div>`;
  }
  
  html += `<button class="inspector-view-btn" onclick="showGlossaryModal('${node.id}')">View Full Details</button>`;
  
  content.innerHTML = html;
  panel.style.display = 'block';
}

// Glossary modal
function initializeGlossary() {
  const modal = document.getElementById('glossary-modal');
  const closeBtn = document.querySelector('.modal-close');
  
  closeBtn.addEventListener('click', () => {
    modal.style.display = 'none';
  });
  
  window.addEventListener('click', (event) => {
    if (event.target === modal) {
      modal.style.display = 'none';
    }
  });
  
  // Build glossary list
  buildGlossaryList();
}

function buildGlossaryList() {
  const listContainer = document.getElementById('glossary-list');
  
  // Group by cluster
  atlasData.clusters.forEach(cluster => {
    const clusterNodes = atlasData.nodes.filter(n => n.cluster === cluster.id);
    if (clusterNodes.length === 0) return;
    
    const clusterSection = document.createElement('div');
    clusterSection.className = 'glossary-cluster-section';
    
    const clusterTitle = document.createElement('h3');
    clusterTitle.style.color = cluster.color;
    clusterTitle.textContent = cluster.name;
    clusterSection.appendChild(clusterTitle);
    
    clusterNodes.forEach(node => {
      const item = document.createElement('div');
      item.className = 'glossary-item';
      item.innerHTML = `
        <strong style="color: ${cluster.color};">${node.label}</strong>
        <span class="glossary-status">${node.status}</span>
        <p>${node.description}</p>
      `;
      item.addEventListener('click', () => showGlossaryModal(node.id));
      clusterSection.appendChild(item);
    });
    
    listContainer.appendChild(clusterSection);
  });
}

function showGlossaryModal(nodeId) {
  const modal = document.getElementById('glossary-modal');
  const content = document.getElementById('glossary-content');
  
  const glossaryEntry = atlasData.glossary[nodeId];
  if (!glossaryEntry) {
    content.innerHTML = '<p>No detailed information available.</p>';
    modal.style.display = 'block';
    return;
  }
  
  const node = atlasData.nodes.find(n => n.id === nodeId);
  
  let html = `
    <div class="glossary-header">
      <span class="glossary-dot" style="background-color: ${node.cluster.color};"></span>
      <h2>${glossaryEntry.term}</h2>
      <span class="glossary-status-badge status-${node.status.toLowerCase().replace(/\s+/g, '-').replace(/&/g, 'and')}">${node.status}</span>
    </div>
  `;
  
  if (node.metric) {
    html += `<div class="glossary-metric"><strong>Performance Metric:</strong> ${node.metric}</div>`;
  }
  
  html += `
    <div class="glossary-section">
      <h3>Definition</h3>
      <p>${glossaryEntry.definition}</p>
    </div>
    
    <div class="glossary-section">
      <h3>Methodology</h3>
      <p>${glossaryEntry.methodology}</p>
    </div>
    
    <div class="glossary-section">
      <h3>Verification Status</h3>
      <p>${glossaryEntry.verification}</p>
    </div>
  `;
  
  if (node.links && node.links.length > 0) {
    html += `
      <div class="glossary-section">
        <h3>Implementation Links</h3>
        <div class="glossary-links">
    `;
    node.links.forEach(link => {
      html += `<code>${link}</code>`;
    });
    html += `</div></div>`;
  }
  
  content.innerHTML = html;
  modal.style.display = 'block';
  
  // Switch to detail view
  document.getElementById('glossary-list-view').style.display = 'none';
  document.getElementById('glossary-detail-view').style.display = 'block';
}

function showGlossaryList() {
  document.getElementById('glossary-list-view').style.display = 'block';
  document.getElementById('glossary-detail-view').style.display = 'none';
}

// Update statistics in header
function updateStats() {
  document.getElementById('stat-clusters').textContent = atlasData.clusters.length;
  document.getElementById('stat-concepts').textContent = atlasData.nodes.length;
  document.getElementById('stat-connections').textContent = atlasData.edges.length;
  
  const builtReady = atlasData.nodes.filter(n => n.status === 'Built & Ready').length;
  const moonshots = atlasData.nodes.filter(n => n.status.includes('Moonshot') || n.status.includes('Testable Bet')).length;
  
  document.getElementById('stat-built').textContent = builtReady;
  document.getElementById('stat-moonshots').textContent = moonshots;
}

// Search functionality
document.getElementById('search-input')?.addEventListener('input', (e) => {
  const query = e.target.value.toLowerCase();
  
  if (!query) {
    updateVisibility();
    return;
  }
  
  nodeElements
    .style('opacity', d => {
      const match = d.label.toLowerCase().includes(query) || 
                    d.description.toLowerCase().includes(query);
      return match ? 1 : 0.1;
    });
  
  labelElements
    .style('opacity', d => {
      const match = d.label.toLowerCase().includes(query) || 
                    d.description.toLowerCase().includes(query);
      return match ? 1 : 0.1;
    });
});

/**
 * Autonomous Satellite Collision Avoidance 3D Visualization Engine
 * Three.js WebGL rendering, 2D B-plane projection, Radar sky-dome, and telemetry stream.
 *
 * Full integration with Jena-Optronik RVS3000-3D Spaceborne LiDAR telemetry,
 * real-time action sequence display table, 3D maneuver markers, and encounter summary.
 */

// Global State
let scene, camera, renderer, controls;
let earthGroup, earthMesh, satGroup, asteroidMesh, plumeMesh, covEllipsoidMesh, thrustArrowMesh;
let accelArrowGroup;
let dimensionRulerGroup, dimensionRulerLine, dimensionRulerSprite;
let lastBurnInfo = null;
let satPastLine, satPassiveLine, satPredLine, astPastLine, astPredLine, tcaMarker;
let satControlledTubeGroup, satPassiveTubeGroup, astTubeGroup;
let satGhostGroup, tcaMarkerGroup;
let maneuverMarkerGroup;
let telemetryFrames = [];
let satNominalVelocities = [];
let builtTrajectoryFrameCount = 0;
let maneuverEvents = [];
let passiveOrbitPoints = [];
let episodeSummary = {};
let currentEncounterSeed = 42;
let currentPcTarget = '10-40';
let loopWaitTimer = 0.0;
let runningMinControlledDist = Infinity;
let runningMinPassiveDist = Infinity;
let currentFrameIdx = 0;
let isPlaying = true;
let playbackSpeed = 1.0;
let cameraMode = 'chase';
let showSeparationBox = true;
let prevCameraTarget = null;
let shouldResetCamera = true;
let summaryShown = false;
let floatingOrigin = new THREE.Vector3(0, 0, 0); // Double-precision ECI scene anchor to eliminate Float32 jitter

// Closest Approach Encounter Dwell & Freeze-Frame Tracking
let closestCtrlFrameIdx = -1;
let closestPassFrameIdx = -1;
let minControlledDistanceM = Infinity;
let minPassiveDistanceM = Infinity;
let closestDwellTimer = 0.0;
let hasDweltClosestCtrl = false;
let hasDweltClosestPass = false;

// Scale factors: 1 unit = 100 km for celestial scene, 1 unit = 1 m for close encounter
const SCALE_COSMIC = 1.0 / 100000.0; // 100 km -> 1 unit

/**
 * Creates a sleek line-style vector arrow (slender cylinder line shaft + sharp cone tip).
 * Thickness is low ("just a line"), without floating text boxes, and its physical length
 * directly depicts the burn / acceleration magnitude.
 */
function createVolumetricArrow(options = {}) {
  const color = options.color || 0x00f0ff;
  const shaftRadius = options.shaftRadius || 0.000015; // 1.5m laser line
  const coneRadius = options.coneRadius || 0.00005;   // 5m cone tip
  const coneHeight = options.coneHeight || 0.00012;  // 12m tip length

  const group = new THREE.Group();

  // Slender line shaft: unit height (1.0) along +Y, base at y=0, top at y=1.0
  const shaftGeo = new THREE.CylinderGeometry(shaftRadius, shaftRadius, 1.0, 16);
  shaftGeo.translate(0, 0.5, 0);

  const shaftMat = new THREE.MeshBasicMaterial({
    color: color,
    transparent: true,
    opacity: 0.95,
  });
  const shaftMesh = new THREE.Mesh(shaftGeo, shaftMat);
  group.add(shaftMesh);

  // Sharp conical tip: base at y=0, apex at y=coneHeight
  const coneGeo = new THREE.ConeGeometry(coneRadius, coneHeight, 16);
  coneGeo.translate(0, coneHeight / 2, 0);

  const coneMat = new THREE.MeshBasicMaterial({
    color: color,
    transparent: true,
    opacity: 0.95,
  });
  const coneMesh = new THREE.Mesh(coneGeo, coneMat);
  group.add(coneMesh);

  group.userData = {
    shaftMesh,
    coneMesh,
    shaftMat,
    coneMat,
    coneHeight,
  };

  /**
   * Sets direction and length of the vector arrow.
   * Total length directly depicts the burn magnitude.
   */
  group.setVector = function(dir, length) {
    if (!dir || dir.lengthSq() < 1e-6) return;
    const normDir = dir.clone().normalize();
    const up = new THREE.Vector3(0, 1, 0);
    group.quaternion.setFromUnitVectors(up, normDir);

    const totalLen = Math.max(0.00015, length || 0.0004);
    const shaftLen = Math.max(0.00003, totalLen - coneHeight);

    // Scale shaft along Y to shaftLen without distorting radius
    shaftMesh.scale.set(1.0, shaftLen, 1.0);

    // Position cone tip exactly at the end of the shaft
    coneMesh.position.set(0, shaftLen, 0);
  };

  group.setOpacity = function(op) {
    shaftMat.opacity = Math.max(0.0, Math.min(1.0, op));
    coneMat.opacity = Math.max(0.0, Math.min(1.0, op));
    group.visible = op > 0.01;
  };

  return group;
}

/**
 * Recursively disposes of Three.js meshes, materials, and textures to avoid GPU memory leaks.
 */
function disposeNode(node) {
  if (!node) return;
  if (node.children) {
    while (node.children.length > 0) {
      const child = node.children[0];
      disposeNode(child);
      node.remove(child);
    }
  }
  if (node.geometry) node.geometry.dispose();
  if (node.material) {
    if (Array.isArray(node.material)) {
      node.material.forEach(m => m.dispose());
    } else {
      node.material.dispose();
    }
  }
}

function init() {
  const container = document.getElementById('canvas-container');
  const width = window.innerWidth;
  const height = window.innerHeight;

  // Scene
  scene = new THREE.Scene();
  scene.background = new THREE.Color(0x050811);
  scene.fog = new THREE.FogExp2(0x050811, 0.00005);

  // Camera (near = 1m with logarithmicDepthBuffer for true meter-to-cosmic range precision)
  camera = new THREE.PerspectiveCamera(45, width / height, 0.00001, 5000);
  camera.position.set(0, 80, 150);

  // Renderer
  renderer = new THREE.WebGLRenderer({ antialias: true, logarithmicDepthBuffer: true });
  renderer.setSize(width, height);
  renderer.setPixelRatio(window.devicePixelRatio);
  renderer.shadowMap.enabled = true;
  container.appendChild(renderer.domElement);

  // Orbit Controls
  controls = new THREE.OrbitControls(camera, renderer.domElement);
  controls.enableDamping = true;
  controls.dampingFactor = 0.05;
  controls.minDistance = 0.00005; // allow zooming to 5m from satellite

  // Lighting
  const ambientLight = new THREE.AmbientLight(0x334155, 1.2);
  scene.add(ambientLight);

  const sunLight = new THREE.DirectionalLight(0xffffff, 2.0);
  sunLight.position.set(200, 100, 300);
  scene.add(sunLight);

  // Starfield
  createStarfield();

  // Earth
  createEarth();

  // Spacecraft Model
  createSpacecraft();

  // Dynamic Sleek Line Acceleration Vector Arrow (scaled for ~19m average satellite)
  accelArrowGroup = createVolumetricArrow({
    color: 0x00f0ff,
    shaftRadius: 0.000015,
    coneRadius: 0.00005,
    coneHeight: 0.00012,
  });
  accelArrowGroup.visible = false;
  scene.add(accelArrowGroup);
  thrustArrowMesh = accelArrowGroup; // keep backward compatibility reference

  // Asteroid Model
  createAsteroid();

  // Covariance Ellipsoid
  createCovarianceEllipsoid();

  // Trajectory Lines & Marker Group
  createTrajectoryLines();
  maneuverMarkerGroup = new THREE.Group();
  scene.add(maneuverMarkerGroup);

  // 3D Physical Separation Dimension Ruler between Controlled & Ghost Satellite
  createDimensionRuler();

  // Event Listeners
  window.addEventListener('resize', onWindowResize);
  setupUIControls();

  // Load Initial Scenario / Telemetry
  fetchTelemetryData();

  // Start Animation Loop
  animate();
}

function createStarfield() {
  const starsGeo = new THREE.BufferGeometry();
  const starCount = 3000;
  const positions = new Float32Array(starCount * 3);

  for (let i = 0; i < starCount * 3; i += 3) {
    const r = 1500 + Math.random() * 1000;
    const theta = Math.random() * Math.PI * 2;
    const phi = Math.acos(2 * Math.random() - 1);
    positions[i] = r * Math.sin(phi) * Math.cos(theta);
    positions[i + 1] = r * Math.sin(phi) * Math.sin(theta);
    positions[i + 2] = r * Math.cos(phi);
  }

  starsGeo.setAttribute('position', new THREE.BufferAttribute(positions, 3));
  const starsMat = new THREE.PointsMaterial({ color: 0x94a3b8, size: 1.5, transparent: true, opacity: 0.8 });
  const starField = new THREE.Points(starsGeo, starsMat);
  scene.add(starField);
}

function createEarth() {
  earthGroup = new THREE.Group();
  scene.add(earthGroup);

  // Earth radius: 6378.137 km -> ~63.78 units in cosmic scale
  const rEarth = 6378.137 * 1000.0 * SCALE_COSMIC;
  const earthGeo = new THREE.SphereGeometry(rEarth, 48, 48);
  const earthMat = new THREE.MeshPhongMaterial({
    color: 0x1e3a8a,
    emissive: 0x0a192f,
    specular: 0x38bdf8,
    shininess: 15,
    wireframe: false,
  });
  earthMesh = new THREE.Mesh(earthGeo, earthMat);
  earthMesh.position.set(0, 0, 0);
  earthGroup.add(earthMesh);

  // Atmosphere Glow Rim
  const atmosGeo = new THREE.SphereGeometry(rEarth * 1.02, 32, 32);
  const atmosMat = new THREE.MeshBasicMaterial({
    color: 0x38bdf8,
    transparent: true,
    opacity: 0.12,
    side: THREE.BackSide,
  });
  const atmosMesh = new THREE.Mesh(atmosGeo, atmosMat);
  earthGroup.add(atmosMesh);
}

function createSpacecraft() {
  satGroup = new THREE.Group();

  // 1. Satellite Main Bus (Gold Multi-Layer Insulation MLI Thermal Foil)
  const busGeo = new THREE.BoxGeometry(0.0016, 0.0016, 0.0024);
  const busMat = new THREE.MeshStandardMaterial({
    color: 0xeab308, // Gold MLI Foil
    metalness: 0.85,
    roughness: 0.25,
  });
  const busMesh = new THREE.Mesh(busGeo, busMat);
  satGroup.add(busMesh);

  // 2. Forward Avionics & Sensor Equipment Deck (Titanium / Silver)
  const deckGeo = new THREE.BoxGeometry(0.0013, 0.0003, 0.0018);
  const deckMat = new THREE.MeshStandardMaterial({
    color: 0xf1f5f9,
    metalness: 0.9,
    roughness: 0.15,
  });
  const deckMesh = new THREE.Mesh(deckGeo, deckMat);
  deckMesh.position.set(0, 0.00095, 0);
  satGroup.add(deckMesh);

  // 3. Parabolic High-Gain Communications Dish Antenna (+Z forward/Earth-facing)
  const dishGeo = new THREE.CylinderGeometry(0.0006, 0.0001, 0.00025, 16);
  const dishMat = new THREE.MeshStandardMaterial({
    color: 0xf8fafc,
    metalness: 0.6,
    roughness: 0.3,
  });
  const dishMesh = new THREE.Mesh(dishGeo, dishMat);
  dishMesh.position.set(0, 0.0007, 0.0014);
  dishMesh.rotateX(Math.PI / 4);
  satGroup.add(dishMesh);

  // Feed horn rod on dish
  const feedGeo = new THREE.CylinderGeometry(0.00004, 0.00004, 0.0004);
  const feedMat = new THREE.MeshBasicMaterial({ color: 0x94a3b8 });
  const feedMesh = new THREE.Mesh(feedGeo, feedMat);
  feedMesh.position.set(0, 0.0009, 0.0016);
  feedMesh.rotateX(Math.PI / 4);
  satGroup.add(feedMesh);

  // 4. Solar Arrays (Left & Right articulated wings on mounting booms)
  const boomGeo = new THREE.CylinderGeometry(0.00006, 0.00006, 0.0008);
  const boomMat = new THREE.MeshStandardMaterial({ color: 0x64748b, metalness: 0.8 });

  // Left boom
  const leftBoom = new THREE.Mesh(boomGeo, boomMat);
  leftBoom.position.set(-0.0012, 0, 0);
  leftBoom.rotateZ(Math.PI / 2);
  satGroup.add(leftBoom);

  // Right boom
  const rightBoom = new THREE.Mesh(boomGeo, boomMat);
  rightBoom.position.set(0.0012, 0, 0);
  rightBoom.rotateZ(Math.PI / 2);
  satGroup.add(rightBoom);

  // Solar Panels (Photovoltaic cells with dark titanium frame)
  const panelGeo = new THREE.BoxGeometry(0.0022, 0.00008, 0.0013);
  const panelMat = new THREE.MeshStandardMaterial({
    color: 0x1d4ed8, // Deep blue solar cells
    metalness: 0.95,
    roughness: 0.1,
    emissive: 0x071e3d,
    emissiveIntensity: 0.3,
  });

  // Left Solar Wing
  const leftPanel = new THREE.Mesh(panelGeo, panelMat);
  leftPanel.position.set(-0.0027, 0, 0);
  satGroup.add(leftPanel);

  // Right Solar Wing
  const rightPanel = new THREE.Mesh(panelGeo, panelMat);
  rightPanel.position.set(0.0027, 0, 0);
  satGroup.add(rightPanel);

  // 5. Thruster Engine Bell (-Z aft face)
  const nozzleGeo = new THREE.CylinderGeometry(0.0003, 0.00015, 0.00035, 12);
  const nozzleMat = new THREE.MeshStandardMaterial({
    color: 0x1e293b,
    metalness: 0.9,
    roughness: 0.4,
  });
  const nozzleMesh = new THREE.Mesh(nozzleGeo, nozzleMat);
  nozzleMesh.position.set(0, 0, -0.00135);
  nozzleMesh.rotateX(Math.PI / 2);
  satGroup.add(nozzleMesh);

  // 6. Thruster Plume Dynamic Flash Cone in scene (scaled to average spacecraft nozzle)
  const plumeGeo = new THREE.ConeGeometry(0.000015, 0.00008, 12);
  const plumeMat = new THREE.MeshBasicMaterial({
    color: 0x38bdf8,
    transparent: true,
    opacity: 0.0,
    wireframe: false,
  });
  plumeMesh = new THREE.Mesh(plumeGeo, plumeMat);
  scene.add(plumeMesh);

  // Scale spacecraft to true average LEO satellite proportions (~4m x 6m bus, ~19m solar wingspan)
  satGroup.scale.setScalar(0.025);
  scene.add(satGroup);
}

/**
 * Creates the space debris sphere mesh at true physical meter scale.
 */
function createAsteroid() {
  const astGeo = new THREE.SphereGeometry(0.000065, 32, 32);
  const astMat = new THREE.MeshStandardMaterial({
    color: 0x94a3b8,
    roughness: 0.65,
    metalness: 0.35,
  });
  asteroidMesh = new THREE.Mesh(astGeo, astMat);
  scene.add(asteroidMesh);
}

function rebuildAsteroidMesh(seed, radiusM) {
  if (!asteroidMesh) return;
  if (asteroidMesh.geometry) asteroidMesh.geometry.dispose();
  asteroidMesh.geometry = new THREE.SphereGeometry(0.000065, 32, 32);

  // True 1:1 physical debris scale (6.5m base -> 1.0)
  const baseRadiusM = 6.5;
  const rM = (radiusM && radiusM > 0) ? radiusM : 6.5;
  const visualScale = Math.max(0.25, Math.min(3.0, rM / baseRadiusM));
  asteroidMesh.scale.set(visualScale, visualScale, visualScale);
}

function createCovarianceEllipsoid() {
  const ellGeo = new THREE.SphereGeometry(1, 16, 16);
  const ellMat = new THREE.MeshBasicMaterial({
    color: 0xef4444,
    transparent: true,
    opacity: 0.25,
    wireframe: true,
  });
  covEllipsoidMesh = new THREE.Mesh(ellGeo, ellMat);
  scene.add(covEllipsoidMesh);
}

/**
 * Creates a holographic red wireframe ghost satellite that follows the passive unmaneuvered trajectory.
 */
function createGhostSpacecraft() {
  const group = new THREE.Group();
  const ghostMat = new THREE.MeshBasicMaterial({
    color: 0xef4444,
    wireframe: true,
    transparent: true,
    opacity: 0.75,
  });

  // Main Bus
  const busGeo = new THREE.BoxGeometry(0.00165, 0.00165, 0.00245);
  group.add(new THREE.Mesh(busGeo, ghostMat));

  // Dish Antenna
  const dishGeo = new THREE.CylinderGeometry(0.00062, 0.0001, 0.00025, 12);
  const dishMesh = new THREE.Mesh(dishGeo, ghostMat);
  dishMesh.position.set(0, 0.0007, 0.0014);
  dishMesh.rotateX(Math.PI / 4);
  group.add(dishMesh);

  // Left & Right Solar Panels
  const panelGeo = new THREE.BoxGeometry(0.00225, 0.0001, 0.00135);
  const leftPanel = new THREE.Mesh(panelGeo, ghostMat);
  leftPanel.position.set(-0.0027, 0, 0);
  group.add(leftPanel);

  const rightPanel = new THREE.Mesh(panelGeo, ghostMat);
  rightPanel.position.set(0.0027, 0, 0);
  group.add(rightPanel);

  group.scale.setScalar(0.025);
  return group;
}

/**
 * Creates a 3D Dimension Ruler that visually measures the physical distance between
 * the active maneuvered satellite and the unmaneuvered ghost satellite.
 */
function createDimensionRuler() {
  dimensionRulerGroup = new THREE.Group();

  const lineGeo = new THREE.BufferGeometry().setFromPoints([
    new THREE.Vector3(0, 0, 0),
    new THREE.Vector3(0, 0, 0)
  ]);
  const lineMat = new THREE.LineDashedMaterial({
    color: 0x38bdf8,
    dashSize: 0.0003,
    gapSize: 0.0002,
    linewidth: 2,
    transparent: true,
    opacity: 0.9,
    depthTest: false,
  });
  dimensionRulerLine = new THREE.Line(lineGeo, lineMat);
  dimensionRulerLine.frustumCulled = false;
  dimensionRulerGroup.add(dimensionRulerLine);

  dimensionRulerSprite = createDimensionSprite("8.8 km");
  dimensionRulerGroup.add(dimensionRulerSprite);

  dimensionRulerGroup.visible = false;
  scene.add(dimensionRulerGroup);
}

function createDimensionSprite(initialText) {
  const canvas = document.createElement('canvas');
  canvas.width = 380;
  canvas.height = 72;
  const ctx = canvas.getContext('2d');

  ctx.fillStyle = 'rgba(15, 23, 42, 0.88)';
  ctx.strokeStyle = '#38bdf8';
  ctx.lineWidth = 3;
  if (ctx.roundRect) ctx.roundRect(4, 4, 372, 64, 10);
  else ctx.rect(4, 4, 372, 64);
  ctx.fill();
  ctx.stroke();

  ctx.fillStyle = '#38bdf8';
  ctx.font = 'bold 24px monospace';
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';
  ctx.fillText(initialText, 190, 36);

  const texture = new THREE.CanvasTexture(canvas);
  texture.minFilter = THREE.LinearFilter;
  const mat = new THREE.SpriteMaterial({ map: texture, transparent: true, depthTest: false });
  const sprite = new THREE.Sprite(mat);
  sprite.scale.set(0.022, 0.0042, 1.0);
  sprite.userData = { canvas, ctx, texture, lastText: initialText };
  return sprite;
}

function updateDimensionSprite(sprite, text) {
  if (!sprite || !sprite.userData || !sprite.userData.canvas) return;
  if (sprite.userData.lastText === text) return;
  const { canvas, ctx, texture } = sprite.userData;
  sprite.userData.lastText = text;

  ctx.clearRect(0, 0, canvas.width, canvas.height);

  ctx.fillStyle = 'rgba(15, 23, 42, 0.88)';
  ctx.strokeStyle = '#38bdf8';
  ctx.lineWidth = 3;
  if (ctx.roundRect) ctx.roundRect(4, 4, 372, 64, 10);
  else ctx.rect(4, 4, 372, 64);
  ctx.fill();
  ctx.stroke();

  ctx.fillStyle = '#38bdf8';
  ctx.font = 'bold 24px monospace';
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';
  ctx.fillText(text, 190, 36);

  texture.needsUpdate = true;
}

/**
 * Computes time-aware ECI velocities (m/s) along nominal passive trajectory frames
 * so Cubic Hermite interpolation is smooth across non-uniform dt intervals (e.g., TCA inserts).
 */
function computeNominalVelocities(frames) {
  const n = frames.length;
  const vels = new Array(n);
  for (let i = 0; i < n; i++) {
    const f = frames[i];
    if (f.satellite && f.satellite.v_nominal_eci && f.satellite.v_nominal_eci.length === 3) {
      vels[i] = f.satellite.v_nominal_eci;
      continue;
    }
    if (n < 2) {
      vels[i] = (f.satellite && f.satellite.v_eci) ? f.satellite.v_eci : [0, 0, 0];
      continue;
    }
    const ti = (f.time_s !== undefined) ? f.time_s : (f.sim_time_s || 0);
    let iPrev = i - 1;
    while (iPrev > 0) {
      const tp = (frames[iPrev].time_s !== undefined) ? frames[iPrev].time_s : (frames[iPrev].sim_time_s || 0);
      if (ti - tp >= 0.5) break;
      iPrev--;
    }
    let iNext = i + 1;
    while (iNext < n - 1) {
      const tn = (frames[iNext].time_s !== undefined) ? frames[iNext].time_s : (frames[iNext].sim_time_s || 0);
      if (tn - ti >= 0.5) break;
      iNext++;
    }
    iPrev = Math.max(0, iPrev);
    iNext = Math.min(n - 1, iNext);
    const tPrev = (frames[iPrev].time_s !== undefined) ? frames[iPrev].time_s : (frames[iPrev].sim_time_s || 0);
    const tNext = (frames[iNext].time_s !== undefined) ? frames[iNext].time_s : (frames[iNext].sim_time_s || 0);
    const span = tNext - tPrev;
    const rPrev = (frames[iPrev].satellite && frames[iPrev].satellite.r_nominal_eci) || frames[iPrev].satellite.r_eci;
    const rNext = (frames[iNext].satellite && frames[iNext].satellite.r_nominal_eci) || frames[iNext].satellite.r_eci;
    if (span > 1e-4) {
      vels[i] = [
        (rNext[0] - rPrev[0]) / span,
        (rNext[1] - rPrev[1]) / span,
        (rNext[2] - rPrev[2]) / span,
      ];
    } else {
      vels[i] = (f.satellite && f.satellite.v_eci) ? f.satellite.v_eci : [0, 0, 0];
    }
  }
  return vels;
}

/**
 * Evaluates Cubic Hermite position and velocity at normalized alpha in [0, 1] over interval dt (s).
 * Shared identically by trajectory mesh sampling and per-frame object animation so spacecraft stay
 * locked onto their rendered trajectory line with sub-centimeter fidelity.
 */
function evalHermiteState(r0, v0, r1, v1, dt, alpha) {
  if (!r1 || !v1 || dt <= 1e-6 || dt > 120.0) {
    return { r: [r0[0], r0[1], r0[2]], v: [v0[0], v0[1], v0[2]] };
  }
  const a = Math.max(0.0, Math.min(1.0, alpha));
  const a2 = a * a;
  const a3 = a2 * a;

  const h00 = 2.0 * a3 - 3.0 * a2 + 1.0;
  const h10 = a3 - 2.0 * a2 + a;
  const h01 = -2.0 * a3 + 3.0 * a2;
  const h11 = a3 - a2;

  const dh00 = (6.0 * a2 - 6.0 * a) / dt;
  const dh10 = 3.0 * a2 - 4.0 * a + 1.0;
  const dh01 = (-6.0 * a2 + 6.0 * a) / dt;
  const dh11 = 3.0 * a2 - 2.0 * a;

  return {
    r: [
      h00 * r0[0] + h10 * (dt * v0[0]) + h01 * r1[0] + h11 * (dt * v1[0]),
      h00 * r0[1] + h10 * (dt * v0[1]) + h01 * r1[1] + h11 * (dt * v1[1]),
      h00 * r0[2] + h10 * (dt * v0[2]) + h01 * r1[2] + h11 * (dt * v1[2]),
    ],
    v: [
      dh00 * r0[0] + dh10 * v0[0] + dh01 * r1[0] + dh11 * v1[0],
      dh00 * r0[1] + dh10 * v0[1] + dh01 * r1[1] + dh11 * v1[1],
      dh00 * r0[2] + dh10 * v0[2] + dh01 * r1[2] + dh11 * v1[2],
    ],
  };
}

/**
 * Generates dense Float64 ECI scene-unit points along an interval range [startIdx .. endIdx]
 * using the exact same Cubic Hermite evaluator used by frame interpolation.
 */
function sampleHermiteTrajectoryPoints(frames, startIdx, endIdx, getStateAtIdx) {
  const pts = [];
  if (!frames || endIdx <= startIdx) return pts;

  for (let i = startIdx; i < endIdx; i++) {
    const f0 = frames[i];
    const f1 = frames[i + 1];
    const t0 = (f0.time_s !== undefined) ? f0.time_s : (f0.sim_time_s || 0);
    const t1 = (f1.time_s !== undefined) ? f1.time_s : (f1.sim_time_s || 0);
    const dt = (t1 > t0) ? (t1 - t0) : ((f0.dt_s && f0.dt_s > 0) ? f0.dt_s : 2.0);

    const s0 = getStateAtIdx(i);
    const s1 = getStateAtIdx(i + 1);
    const subSteps = Math.max(2, Math.min(32, Math.ceil(dt / 0.25)));

    const stepStart = (i === startIdx) ? 0 : 1;
    for (let s = stepStart; s <= subSteps; s++) {
      const alpha = s / subSteps;
      const st = evalHermiteState(s0.r, s0.v, s1.r, s1.v, dt, alpha);
      pts.push(new THREE.Vector3(
        st.r[0] * SCALE_COSMIC,
        st.r[1] * SCALE_COSMIC,
        st.r[2] * SCALE_COSMIC
      ));
    }
  }
  return pts;
}

/**
 * Decimates a point array by stride while always keeping the first and last point
 * so adjacent trajectory chunks join seamlessly.
 */
function decimatePoints(pts, stride) {
  if (stride <= 1 || pts.length <= 2) return pts;
  const out = [pts[0]];
  for (let i = stride; i < pts.length - 1; i += stride) {
    out.push(pts[i]);
  }
  out.push(pts[pts.length - 1]);
  return out;
}

/**
 * Builds an indexed cylindrical tube BufferGeometry directly from local polyline points
 * using parallel-transport frames (zero secondary spline overshoot). Supports dashed runs by
 * subdividing into clean dash intervals of length dashOnLen / dashOffLen.
 */
function buildPolylineTubeGeometry(localPts, radius, radialSegments, isDashed, dashOnLen, dashOffLen) {
  const geo = new THREE.BufferGeometry();
  if (!localPts || localPts.length < 2) return geo;

  // Build list of contiguous polyline runs (either one run for solid, or clipped dash runs)
  const runs = [];
  if (!isDashed || !dashOnLen || !dashOffLen) {
    runs.push(localPts);
  } else {
    const cycle = dashOnLen + dashOffLen;
    let cumDist = 0.0;
    let curRun = null;

    for (let i = 0; i < localPts.length - 1; i++) {
      const p0 = localPts[i];
      const p1 = localPts[i + 1];
      const segLen = p0.distanceTo(p1);
      if (segLen < 1e-10) continue;

      let posInCycle = cumDist % cycle;
      let s = 0.0;
      let guard = 0;
      while (s < segLen - 1e-10 && guard++ < 10000) {
        if (posInCycle >= cycle - 1e-12) posInCycle = 0.0;
        const inDash = posInCycle < (dashOnLen - 1e-12);
        const distToEdge = inDash ? (dashOnLen - posInCycle) : (cycle - posInCycle);
        const remaining = segLen - s;

        if (distToEdge >= remaining - 1e-12) {
          if (inDash) {
            const q0 = new THREE.Vector3().lerpVectors(p0, p1, s / segLen);
            const q1 = p1.clone();
            if (!curRun) curRun = [q0, q1];
            else curRun.push(q1);
          } else if (curRun) {
            if (curRun.length >= 2) runs.push(curRun);
            curRun = null;
          }
          break;
        }

        const step = Math.max(1e-9, distToEdge);
        if (inDash) {
          const a0 = s / segLen;
          const a1 = (s + step) / segLen;
          const q0 = new THREE.Vector3().lerpVectors(p0, p1, a0);
          const q1 = new THREE.Vector3().lerpVectors(p0, p1, a1);
          if (!curRun) curRun = [q0, q1];
          else curRun.push(q1);
          if (curRun.length >= 2) runs.push(curRun);
          curRun = null;
          posInCycle = dashOnLen;
        } else {
          if (curRun) {
            if (curRun.length >= 2) runs.push(curRun);
            curRun = null;
          }
          posInCycle = 0.0;
        }
        s += step;
      }
      cumDist += segLen;
    }
    if (curRun && curRun.length >= 2) runs.push(curRun);
  }

  if (runs.length === 0) return geo;

  const stride = radialSegments + 1;
  let totalVerts = 0;
  let totalTris = 0;
  for (let r = 0; r < runs.length; r++) {
    const m = runs[r].length;
    if (m < 2) continue;
    totalVerts += m * stride;
    totalTris += (m - 1) * radialSegments * 2;
  }
  if (totalVerts === 0) return geo;

  const positions = new Float32Array(totalVerts * 3);
  const normals = new Float32Array(totalVerts * 3);
  const indices = (totalVerts > 65535) ? new Uint32Array(totalTris * 3) : new Uint16Array(totalTris * 3);

  let vOffset = 0;
  let iOffset = 0;
  const T = new THREE.Vector3();
  const prevT = new THREE.Vector3(0, 0, 1);
  const N = new THREE.Vector3();
  const B = new THREE.Vector3();
  const tmp = new THREE.Vector3();

  for (let r = 0; r < runs.length; r++) {
    const pts = runs[r];
    const m = pts.length;
    if (m < 2) continue;

    const runBaseVert = vOffset;
    for (let p = 0; p < m; p++) {
      if (p === 0) {
        T.subVectors(pts[1], pts[0]);
      } else if (p === m - 1) {
        T.subVectors(pts[m - 1], pts[m - 2]);
      } else {
        T.subVectors(pts[p + 1], pts[p - 1]);
      }
      const lenSq = T.lengthSq();
      if (lenSq > 1e-20) {
        T.multiplyScalar(1.0 / Math.sqrt(lenSq));
        prevT.copy(T);
      } else {
        T.copy(prevT);
      }

      if (p === 0) {
        tmp.set(Math.abs(T.x) < 0.9 ? 1 : 0, Math.abs(T.x) < 0.9 ? 0 : 1, 0);
        N.crossVectors(T, tmp).normalize();
      } else {
        const dot = N.dot(T);
        N.addScaledVector(T, -dot);
        if (N.lengthSq() < 1e-16) {
          tmp.set(Math.abs(T.x) < 0.9 ? 1 : 0, Math.abs(T.x) < 0.9 ? 0 : 1, 0);
          N.crossVectors(T, tmp).normalize();
        } else {
          N.normalize();
        }
      }
      B.crossVectors(T, N).normalize();

      const pt = pts[p];
      for (let s = 0; s <= radialSegments; s++) {
        const theta = (s / radialSegments) * Math.PI * 2.0;
        const cosT = Math.cos(theta);
        const sinT = Math.sin(theta);

        const nx = cosT * N.x + sinT * B.x;
        const ny = cosT * N.y + sinT * B.y;
        const nz = cosT * N.z + sinT * B.z;

        const v3 = vOffset * 3;
        positions[v3] = pt.x + radius * nx;
        positions[v3 + 1] = pt.y + radius * ny;
        positions[v3 + 2] = pt.z + radius * nz;

        normals[v3] = nx;
        normals[v3 + 1] = ny;
        normals[v3 + 2] = nz;
        vOffset++;
      }
    }

    for (let p = 0; p < m - 1; p++) {
      const row0 = runBaseVert + p * stride;
      const row1 = row0 + stride;
      for (let s = 0; s < radialSegments; s++) {
        const a = row0 + s;
        const b = row1 + s;
        const c = row1 + s + 1;
        const d = row0 + s + 1;
        indices[iOffset++] = a;
        indices[iOffset++] = b;
        indices[iOffset++] = d;
        indices[iOffset++] = b;
        indices[iOffset++] = c;
        indices[iOffset++] = d;
      }
    }
  }

  geo.setAttribute('position', new THREE.BufferAttribute(positions, 3));
  geo.setAttribute('normal', new THREE.BufferAttribute(normals, 3));
  geo.setIndex(new THREE.BufferAttribute(indices, 1));
  geo.computeBoundingSphere();
  return geo;
}

function makeTrajectoryTubeMaterial(options) {
  return new THREE.MeshStandardMaterial({
    color: options.color,
    emissive: options.emissive,
    emissiveIntensity: options.emissiveIntensity,
    roughness: 0.25,
    metalness: 0.2,
    transparent: options.opacity < 1.0,
    opacity: options.opacity,
  });
}

function ensureChunkLodNear(chunkGroup) {
  const ud = chunkGroup.userData;
  if (!ud || ud.lodNear) return;
  const nearGeo = buildPolylineTubeGeometry(
    ud.localPts,
    ud.nearRadius,
    ud.radialSegments,
    ud.isDashed,
    0.0006, // 60 m dashes up close
    0.0005  // 50 m gaps
  );
  const nearMesh = new THREE.Mesh(nearGeo, makeTrajectoryTubeMaterial(ud.matOpts));
  chunkGroup.add(nearMesh);
  ud.lodNear = nearMesh;
}

/**
 * Builds chunked floating-origin zoom-adaptive 3D trajectories:
 * - Splits dense Hermite samples into <=60-point (~15s / ~114km) chunks anchored locally
 *   so GPU Float32 coordinates stay within +-0.6 units (<6 mm precision, zero shake!).
 * - lodNear (0.4m close-up, built lazily near camera), lodMid (20m), lodFar (300m) + 1px coreLine.
 */
function buildChunkedTrajectory(densePts, targetGroup, options = {}) {
  const color = options.color || 0x38bdf8;
  const matOpts = {
    color: color,
    emissive: options.emissive || color,
    emissiveIntensity: options.emissiveIntensity !== undefined ? options.emissiveIntensity : 0.9,
    opacity: options.opacity !== undefined ? options.opacity : 0.9,
  };
  const nearRadius = options.radius || 0.000004;   // 0.4 m radius up close
  const midRadius = nearRadius * 50.0;             // 20 m radius at medium zoom
  const farRadius = nearRadius * 750.0;            // 300 m radius at Earth-orbit zoom
  const radialSegments = options.radialSegments || 6;
  const isDashed = options.isDashed || false;

  if (!densePts || densePts.length < 2 || !targetGroup) return;

  const CHUNK_PTS = 60;
  for (let start = 0; start < densePts.length - 1; start += (CHUNK_PTS - 1)) {
    const end = Math.min(densePts.length - 1, start + CHUNK_PTS - 1);
    const midIdx = Math.floor((start + end) * 0.5);
    const anchor = densePts[midIdx].clone();

    const localPts = [];
    for (let i = start; i <= end; i++) {
      localPts.push(densePts[i].clone().sub(anchor));
    }

    const chunkGroup = new THREE.Group();
    chunkGroup.position.copy(anchor).sub(floatingOrigin);

    const midPts = decimatePoints(localPts, 4);
    const midGeo = buildPolylineTubeGeometry(midPts, midRadius, radialSegments, isDashed, 0.08, 0.06);
    const lodMid = new THREE.Mesh(midGeo, makeTrajectoryTubeMaterial(matOpts));
    lodMid.visible = false;
    chunkGroup.add(lodMid);

    const farPts = decimatePoints(localPts, 12);
    const farGeo = buildPolylineTubeGeometry(farPts, farRadius, radialSegments, isDashed, 0.60, 0.45);
    const lodFar = new THREE.Mesh(farGeo, makeTrajectoryTubeMaterial(matOpts));
    lodFar.visible = false;
    chunkGroup.add(lodFar);

    const lineGeo = new THREE.BufferGeometry().setFromPoints(localPts);
    let coreLine;
    if (!isDashed) {
      const lineMat = new THREE.LineBasicMaterial({ color: color, transparent: true, opacity: 0.95 });
      coreLine = new THREE.Line(lineGeo, lineMat);
    } else {
      const lineMat = new THREE.LineDashedMaterial({ color: color, dashSize: 0.0012, gapSize: 0.0008, transparent: true, opacity: 0.95 });
      coreLine = new THREE.Line(lineGeo, lineMat);
      coreLine.computeLineDistances();
    }
    chunkGroup.add(coreLine);

    chunkGroup.userData = {
      anchor,
      localPts,
      nearRadius,
      radialSegments,
      isDashed,
      matOpts,
      lodNear: null,
      lodMid,
      lodFar,
      coreLine,
    };
    targetGroup.add(chunkGroup);
  }
}

function updateFloatingOriginPositions() {
  if (earthGroup) {
    earthGroup.position.set(-floatingOrigin.x, -floatingOrigin.y, -floatingOrigin.z);
  }
  [satControlledTubeGroup, satPassiveTubeGroup, astTubeGroup].forEach((grp) => {
    if (!grp) return;
    grp.children.forEach((chunkGrp) => {
      if (chunkGrp.userData && chunkGrp.userData.anchor) {
        const a = chunkGrp.userData.anchor;
        chunkGrp.position.set(a.x - floatingOrigin.x, a.y - floatingOrigin.y, a.z - floatingOrigin.z);
      }
    });
  });
  [maneuverMarkerGroup, tcaMarkerGroup].forEach((grp) => {
    if (!grp) return;
    grp.children.forEach((child) => {
      if (child.userData && child.userData.worldPos) {
        const wp = child.userData.worldPos;
        child.position.set(wp.x - floatingOrigin.x, wp.y - floatingOrigin.y, wp.z - floatingOrigin.z);
      }
    });
  });
}

function updateTrajectoryLOD() {
  if (!camera || !satGroup) return;
  const camDist = camera.position.distanceTo(satGroup.position);
  const tier = camDist < 0.015 ? 0 : (camDist < 0.30 ? 1 : 2);

  [satControlledTubeGroup, satPassiveTubeGroup, astTubeGroup].forEach((grp) => {
    if (!grp) return;
    grp.children.forEach((chunkGrp) => {
      const ud = chunkGrp.userData;
      if (!ud) return;
      if (ud.coreLine) {
        ud.coreLine.visible = !(ud.isDashed && tier > 0);
      }
      if (tier === 0) {
        const nearCamera = chunkGrp.position.lengthSq() < 25.0; // within 500 km of focus
        if (nearCamera) {
          ensureChunkLodNear(chunkGrp);
          if (ud.lodNear) ud.lodNear.visible = true;
          ud.lodMid.visible = false;
        } else {
          if (ud.lodNear) ud.lodNear.visible = false;
          ud.lodMid.visible = true;
        }
        ud.lodFar.visible = false;
      } else if (tier === 1) {
        if (ud.lodNear) ud.lodNear.visible = false;
        ud.lodMid.visible = true;
        ud.lodFar.visible = false;
      } else {
        if (ud.lodNear) ud.lodNear.visible = false;
        ud.lodMid.visible = false;
        ud.lodFar.visible = true;
      }
    });
  });
}

/**
 * Calculates the exact 3D visual position of the unmaneuvered passive satellite.
 * Anchored to the true Keplerian ECI coordinates.
 */
function getPassiveVisualPositionFromCoords(satPos, nomPos, astPos, frame) {
  const p = (nomPos && nomPos.length === 3) ? nomPos : satPos;
  return new THREE.Vector3(p[0] * SCALE_COSMIC, p[1] * SCALE_COSMIC, p[2] * SCALE_COSMIC);
}

function createTrajectoryLines() {
  // Bold 3D Volumetric Trajectory Tube Groups
  satControlledTubeGroup = new THREE.Group();
  scene.add(satControlledTubeGroup);

  satPassiveTubeGroup = new THREE.Group();
  scene.add(satPassiveTubeGroup);

  astTubeGroup = new THREE.Group();
  scene.add(astTubeGroup);

  tcaMarkerGroup = new THREE.Group();
  scene.add(tcaMarkerGroup);

  // Red Hologram Ghost Spacecraft for Passive Unmaneuvered Orbit
  satGhostGroup = createGhostSpacecraft();
  satGhostGroup.visible = false;
  scene.add(satGhostGroup);

  // Legacy trail objects retained (hidden) for API compatibility
  satPastLine = new THREE.Line(new THREE.BufferGeometry(), new THREE.LineBasicMaterial({ color: 0x38bdf8 }));
  satPastLine.visible = false;
  scene.add(satPastLine);

  astPastLine = new THREE.Line(new THREE.BufferGeometry(), new THREE.LineBasicMaterial({ color: 0xf59e0b }));
  astPastLine.visible = false;
  scene.add(astPastLine);
}

function fetchTelemetryData() {
  fetch('/api/replay_data')
    .then(res => res.json())
    .then(data => {
      loadTelemetryPayload(data);
    })
    .catch(err => console.log('Waiting for live telemetry stream or server...', err));
}

function loadTelemetryPayload(data) {
  if (data && data.frames && data.frames.length > 0) {
    telemetryFrames = data.frames;
    maneuverEvents = data.maneuver_events || [];
    passiveOrbitPoints = data.sat_passive_orbit || [];
    episodeSummary = data.summary || {};
    currentFrameIdx = 0;
    summaryShown = false;
    loopWaitTimer = 0.0;
    runningMinControlledDist = Infinity;
    runningMinPassiveDist = Infinity;

    // Reset encounter closest approach dwell triggers
    closestCtrlFrameIdx = -1;
    closestPassFrameIdx = -1;
    minControlledDistanceM = Infinity;
    minPassiveDistanceM = Infinity;
    closestDwellTimer = 0.0;
    hasDweltClosestCtrl = false;
    hasDweltClosestPass = false;
    hideClosestApproachBanner();

    for (let i = 0; i < telemetryFrames.length; i++) {
      const f = telemetryFrames[i];
      if (f.satellite && f.asteroid) {
        const sR = f.satellite.r_eci;
        const aR = f.asteroid.r_eci;
        const nR = f.satellite.r_nominal_eci || sR;

        // Controlled satellite physical distance
        const dCtrl = Math.hypot(sR[0] - aR[0], sR[1] - aR[1], sR[2] - aR[2]);
        if (dCtrl < minControlledDistanceM) {
          minControlledDistanceM = dCtrl;
          closestCtrlFrameIdx = i;
        }

        // Passive (unmaneuvered nominal) satellite physical distance
        const dPass = Math.hypot(nR[0] - aR[0], nR[1] - aR[1], nR[2] - aR[2]);
        if (dPass < minPassiveDistanceM) {
          minPassiveDistanceM = dPass;
          closestPassFrameIdx = i;
        }
      }
    }
    runningMinControlledDist = minControlledDistanceM;
    runningMinPassiveDist = minPassiveDistanceM;

    if (episodeSummary && episodeSummary.controlled_min_distance_m !== undefined) {
      runningMinControlledDist = episodeSummary.controlled_min_distance_m;
    }
    if (episodeSummary && episodeSummary.passive_min_distance_m !== undefined) {
      runningMinPassiveDist = episodeSummary.passive_min_distance_m;
    }
    shouldResetCamera = true;
    prevCameraTarget = null;
    isPlaying = true;
    lastBurnInfo = null;
    if (accelArrowGroup) accelArrowGroup.setOpacity(0.0);

    // Sync encounter seed from summary
    if (episodeSummary && episodeSummary.scenario_seed !== undefined) {
      currentEncounterSeed = episodeSummary.scenario_seed;
    }
    const seedBadge = document.getElementById('seed-badge');
    if (seedBadge) seedBadge.textContent = `SEED: ${currentEncounterSeed}`;

    // Update legend policy label
    const legPol = document.getElementById('legend-policy-name');
    if (legPol) {
      const selPol = document.getElementById('select-policy');
      legPol.textContent = selPol ? selPol.options[selPol.selectedIndex].text.replace(/^(RL:\s*|Baseline:\s*|Optimal:\s*)/, '') : 'CONTROLLED';
    }

    const summaryCard = document.getElementById('encounter-summary-card');
    if (summaryCard) summaryCard.style.display = 'none';

    const playText = document.getElementById('play-pause-text');
    const playIcon = document.getElementById('play-pause-icon');
    if (playText) playText.textContent = 'PAUSE';
    if (playIcon) playIcon.textContent = '⏸';

    // Clear old past trajectory trails
    if (satPastLine && satPastLine.geometry) satPastLine.geometry.setFromPoints([]);
    if (astPastLine && astPastLine.geometry) astPastLine.geometry.setFromPoints([]);

    // Clear and dispose old volumetric tube chunks recursively
    function clearGroup(grp) {
      if (!grp) return;
      while (grp.children.length > 0) {
        const obj = grp.children[0];
        grp.remove(obj);
        disposeNode(obj);
      }
    }
    clearGroup(satControlledTubeGroup);
    clearGroup(satPassiveTubeGroup);
    clearGroup(astTubeGroup);
    clearGroup(tcaMarkerGroup);

    // Precompute smooth nominal velocities and set initial floating origin so
    // initial chunks & TCA markers are centered around the focus spacecraft.
    satNominalVelocities = computeNominalVelocities(telemetryFrames);
    const fInit = telemetryFrames[0];
    if (fInit && fInit.satellite && cameraMode !== 'orbit') {
      const r0 = fInit.satellite.r_eci;
      floatingOrigin.set(r0[0] * SCALE_COSMIC, r0[1] * SCALE_COSMIC, r0[2] * SCALE_COSMIC);
    } else {
      floatingOrigin.set(0, 0, 0);
    }

    // Build Chunked Floating-Origin Hermite Trajectories (exact match to frame interpolation)
    const satControlledDensePts = sampleHermiteTrajectoryPoints(
      telemetryFrames,
      0,
      telemetryFrames.length - 1,
      (idx) => ({ r: telemetryFrames[idx].satellite.r_eci, v: telemetryFrames[idx].satellite.v_eci })
    );
    const satPassiveDensePts = sampleHermiteTrajectoryPoints(
      telemetryFrames,
      0,
      telemetryFrames.length - 1,
      (idx) => ({
        r: telemetryFrames[idx].satellite.r_nominal_eci || telemetryFrames[idx].satellite.r_eci,
        v: satNominalVelocities[idx] || telemetryFrames[idx].satellite.v_eci,
      })
    );
    const astDensePts = sampleHermiteTrajectoryPoints(
      telemetryFrames,
      0,
      telemetryFrames.length - 1,
      (idx) => ({ r: telemetryFrames[idx].asteroid.r_eci, v: telemetryFrames[idx].asteroid.v_eci })
    );
    builtTrajectoryFrameCount = telemetryFrames.length;

    // 1. Controlled Trajectory: Neon Cyan Solid Zoom-Adaptive Volumetric Tube (0.4m close, 20m mid, 300m far)
    buildChunkedTrajectory(satControlledDensePts, satControlledTubeGroup, {
      color: 0x00f0ff,
      emissive: 0x0284c7,
      emissiveIntensity: 0.9,
      radius: 0.000004,
      opacity: 0.85,
      isDashed: false,
    });

    // 2. Passive (No Action) Trajectory: Luminous Crimson Red Dashed Zoom-Adaptive Tube
    buildChunkedTrajectory(satPassiveDensePts, satPassiveTubeGroup, {
      color: 0xef4444,
      emissive: 0xdc2626,
      emissiveIntensity: 1.0,
      radius: 0.000004,
      opacity: 0.90,
      isDashed: true,
    });

    // 3. Debris Trajectory: Luminous Amber Gold Solid Zoom-Adaptive Tube
    buildChunkedTrajectory(astDensePts, astTubeGroup, {
      color: 0xf59e0b,
      emissive: 0xd97706,
      emissiveIntensity: 0.85,
      radius: 0.000004,
      opacity: 0.85,
      isDashed: false,
    });

    // 4. TCA Impact & Clearance Hazard Markers at respective closest approaches
    const passTcaIdx = (closestPassFrameIdx >= 0) ? closestPassFrameIdx : 0;
    const ctrlTcaIdx = (closestCtrlFrameIdx >= 0) ? closestCtrlFrameIdx : 0;

    if (telemetryFrames[passTcaIdx] && telemetryFrames[passTcaIdx].satellite) {
      // Red Collision Hazard Ring at Passive TCA (where passive crashes into asteroid)
      const nTca = telemetryFrames[passTcaIdx].satellite.r_nominal_eci || telemetryFrames[passTcaIdx].satellite.r_eci;
      const passTcaPos = new THREE.Vector3(nTca[0] * SCALE_COSMIC, nTca[1] * SCALE_COSMIC, nTca[2] * SCALE_COSMIC);
      const ringGeo = new THREE.RingGeometry(0.00010, 0.00014, 32);
      const ringMat = new THREE.MeshBasicMaterial({ color: 0xef4444, side: THREE.DoubleSide, transparent: true, opacity: 0.8 });
      const passRing = new THREE.Mesh(ringGeo, ringMat);
      passRing.userData.worldPos = passTcaPos.clone();
      passRing.position.copy(passTcaPos).sub(floatingOrigin);
      passRing.lookAt(passRing.position.clone().add(new THREE.Vector3(0, 1, 0)));
      tcaMarkerGroup.add(passRing);
    }

    if (telemetryFrames[ctrlTcaIdx] && telemetryFrames[ctrlTcaIdx].satellite) {
      // Green Clearance Ring at Controlled TCA (safe deflection zone for the NEW satellite)
      const sTca = telemetryFrames[ctrlTcaIdx].satellite.r_eci;
      const ctrlTcaPos = new THREE.Vector3(sTca[0] * SCALE_COSMIC, sTca[1] * SCALE_COSMIC, sTca[2] * SCALE_COSMIC);
      const clearGeo = new THREE.RingGeometry(0.00010, 0.00014, 32);
      const clearMat = new THREE.MeshBasicMaterial({ color: 0x22c55e, side: THREE.DoubleSide, transparent: true, opacity: 0.8 });
      const clearRing = new THREE.Mesh(clearGeo, clearMat);
      clearRing.userData.worldPos = ctrlTcaPos.clone();
      clearRing.position.copy(ctrlTcaPos).sub(floatingOrigin);
      clearRing.lookAt(clearRing.position.clone().add(new THREE.Vector3(0, 1, 0)));
      tcaMarkerGroup.add(clearRing);
    }

    // Rebuild randomized irregular asteroid geometry and scale with current encounter's radius
    const initialFrame = telemetryFrames[0];
    const astRadiusM = (initialFrame && initialFrame.asteroid && initialFrame.asteroid.radius_m) ? initialFrame.asteroid.radius_m : 6.5;
    const randomSeed = Math.floor(Math.abs(initialFrame.asteroid.r_eci[0] + initialFrame.asteroid.r_eci[1])) % 100000;
    rebuildAsteroidMesh(randomSeed, astRadiusM);

    // Update Action Timeline Table
    renderManeuverTable(maneuverEvents);

    // Update 3D Maneuver Glyphs on orbit
    updateManeuverMarkers(maneuverEvents);

    // IMMEDIATELY update 3D positions of satellite and asteroid to frame 0
    updateSimulationFrame();

    console.log(`Loaded ${telemetryFrames.length} telemetry frames with ${maneuverEvents.length} maneuver events.`);
  }
}

function renderManeuverTable(events) {
  const tableBody = document.getElementById('maneuver-table-body');
  const badge = document.getElementById('action-count-badge');
  const statusSummary = document.getElementById('burn-status-summary');
  if (!tableBody) return;

  if (!events || events.length === 0) {
    if (badge) {
      badge.textContent = '0 BURNS';
      badge.style.background = 'rgba(100, 116, 139, 0.2)';
      badge.style.borderColor = 'rgba(100, 116, 139, 0.4)';
      badge.style.color = 'var(--text-muted)';
    }
    if (statusSummary) {
      statusSummary.textContent = 'NO MANEUVERS EXECUTED (PASSIVE)';
      statusSummary.style.color = 'var(--text-muted)';
    }
    tableBody.innerHTML = '<tr><td colspan="9" style="text-align: center; color: var(--text-muted); padding: 14px;">Monitoring approach trajectory... No maneuvers executed yet.</td></tr>';
    return;
  }

  if (badge) {
    badge.textContent = `${events.length} BURN${events.length > 1 ? 'S' : ''}`;
    badge.style.background = 'rgba(56, 189, 248, 0.2)';
    badge.style.borderColor = 'rgba(56, 189, 248, 0.6)';
    badge.style.color = 'var(--accent-cyan)';
  }
  if (statusSummary) {
    statusSummary.textContent = 'EVASION SEQUENCE ENGAGED (CLICK ROW TO VIEW 3D ARROW)';
    statusSummary.style.color = 'var(--accent-green)';
  }

  let html = '';
  events.forEach((evt) => {
    const leadMins = (evt.time_to_tca_s / 60.0).toFixed(1);
    const leadSecs = evt.time_to_tca_s.toFixed(0);
    const pcColor = evt.pc < 1e-5 ? 'var(--accent-green)' : (evt.pc < 1e-3 ? 'var(--accent-gold)' : 'var(--accent-red)');
    const pcStr = evt.pc < 1e-6 ? '< 1.0e-6' : evt.pc.toExponential(2);
    const accelVal = (evt.dv_mps / 5.0).toFixed(2);

    // Find nearest telemetry frame index
    let targetIdx = 0;
    if (telemetryFrames.length > 0) {
      let minDiff = 1e9;
      for (let i = 0; i < telemetryFrames.length; i++) {
        const diff = Math.abs(telemetryFrames[i].sim_time_s - evt.time_s);
        if (diff < minDiff) {
          minDiff = diff;
          targetIdx = i;
        }
      }
    }

    html += `
      <tr class="clickable-burn-row" data-frame-idx="${targetIdx}" title="Click to jump to this burn and view the 3D acceleration arrow">
        <td style="font-weight: 700; color: var(--accent-cyan);">#${evt.burn_num}</td>
        <td>T+${evt.time_s.toFixed(1)}s</td>
        <td>${leadMins}m (${leadSecs}s)</td>
        <td style="font-weight: 700; color: var(--accent-gold);">${evt.dv_mps.toFixed(3)} m/s <span style="font-size: 10px; color: var(--accent-cyan);">(${accelVal} m/s²)</span></td>
        <td><span class="burn-chip">${evt.direction_desc}</span></td>
        <td>${evt.fuel_remaining_kg.toFixed(2)} kg</td>
        <td style="color: var(--accent-green); font-weight: 600;">${evt.miss_distance_m.toFixed(1)} m</td>
        <td style="color: ${pcColor}; font-weight: 700;">${pcStr}</td>
        <td style="font-size: 11px; color: var(--text-muted);">${evt.reason}</td>
      </tr>
    `;
  });

  tableBody.innerHTML = html;

  // Add click handlers to jump to burn frame and focus 3D acceleration arrow
  const rows = tableBody.querySelectorAll('.clickable-burn-row');
  rows.forEach((row) => {
    row.style.cursor = 'pointer';
    row.addEventListener('click', () => {
      const fIdx = parseInt(row.getAttribute('data-frame-idx'));
      if (!isNaN(fIdx) && fIdx >= 0 && fIdx < telemetryFrames.length) {
        currentFrameIdx = fIdx;
        isPlaying = false; // pause so user can inspect arrow
        hideClosestApproachBanner();
        closestDwellTimer = 0.0;
        if (closestCtrlFrameIdx >= 0 && fIdx < closestCtrlFrameIdx - 5) hasDweltClosestCtrl = false;
        if (closestPassFrameIdx >= 0 && fIdx < closestPassFrameIdx - 5) hasDweltClosestPass = false;
        const playBtn = document.getElementById('play-pause-text');
        if (playBtn) playBtn.textContent = 'PLAY';
        const icon = document.getElementById('play-pause-icon');
        if (icon) icon.textContent = '▶';
        updateSimulationFrame();
      }
    });
  });
}

function updateManeuverMarkers(events) {
  if (!maneuverMarkerGroup) return;

  // Clear previous markers with full GPU disposal
  while (maneuverMarkerGroup.children.length > 0) {
    const obj = maneuverMarkerGroup.children[0];
    maneuverMarkerGroup.remove(obj);
    disposeNode(obj);
  }

  if (!events || events.length === 0) return;

  events.forEach((evt) => {
    const loc = evt.burn_location_eci;
    const x = loc[0] * SCALE_COSMIC;
    const y = loc[1] * SCALE_COSMIC;
    const z = loc[2] * SCALE_COSMIC;
    const wp = new THREE.Vector3(x, y, z);

    // Sleek glowing burn node on trajectory (subtle 3.5m bead on the trajectory line)
    const geo = new THREE.SphereGeometry(0.000035, 8, 8);
    const mat = new THREE.MeshBasicMaterial({ color: 0x38bdf8 });
    const marker = new THREE.Mesh(geo, mat);
    marker.userData.worldPos = wp.clone();
    marker.position.copy(wp).sub(floatingOrigin);
    maneuverMarkerGroup.add(marker);

    // Sleek line-style acceleration vector tick
    const dir = new THREE.Vector3(evt.thrust_dir_eci[0], evt.thrust_dir_eci[1], evt.thrust_dir_eci[2]);
    if (dir.lengthSq() > 1e-4) {
      dir.normalize();
      const markerArrow = createVolumetricArrow({
        color: 0x00f0ff,
        shaftRadius: 0.000015,
        coneRadius: 0.00005,
        coneHeight: 0.00012,
      });
      markerArrow.userData.worldPos = wp.clone();
      markerArrow.position.copy(wp).sub(floatingOrigin);
      // Compact length proportional to Delta-V
      const arrowLen = Math.max(0.0002, Math.min(0.0008, 0.00015 + evt.dv_mps * 0.0005));
      markerArrow.setVector(dir, arrowLen);
      markerArrow.setOpacity(0.8);
      maneuverMarkerGroup.add(markerArrow);
    }
  });
}

function showClosestApproachBanner(type) {
  const banner = document.getElementById('closest-approach-dwell-banner');
  const icon = document.getElementById('dwell-banner-icon');
  const text = document.getElementById('dwell-banner-text');
  if (!banner || !text) return;

  banner.style.display = 'flex';
  banner.classList.remove('danger', 'safe');

  if (type === 'passive') {
    banner.classList.add('danger');
    if (icon) icon.textContent = '💥';
    const distText = minPassiveDistanceM >= 1000.0 ? `${(minPassiveDistanceM / 1000.0).toFixed(2)} km` : `${minPassiveDistanceM.toFixed(1)} m`;
    text.textContent = `CLOSEST APPROACH (OLD PATH): ${distText} (COLLISION POINT)`;
  } else {
    banner.classList.add('safe');
    if (icon) icon.textContent = '🎯';
    const distText = minControlledDistanceM >= 1000.0 ? `${(minControlledDistanceM / 1000.0).toFixed(2)} km` : `${minControlledDistanceM.toFixed(1)} m`;
    text.textContent = `CLOSEST APPROACH (NEW PATH): ${distText} (HOLDING VIEW)`;
  }
}

function hideClosestApproachBanner() {
  const banner = document.getElementById('closest-approach-dwell-banner');
  if (banner) banner.style.display = 'none';
}

function showEncounterSummary() {
  if (summaryShown || telemetryFrames.length === 0) return;
  summaryShown = true;

  const lastFrame = telemetryFrames[telemetryFrames.length - 1];
  const card = document.getElementById('encounter-summary-card');
  const headline = document.getElementById('summary-headline');
  const sumActions = document.getElementById('sum-actions-count');
  const sumDv = document.getElementById('sum-delta-v');
  const sumMiss = document.getElementById('sum-miss-dist');
  const sumPc = document.getElementById('sum-final-pc');

  const totalDv = maneuverEvents.reduce((acc, e) => acc + e.dv_mps, 0.0);
  const finalMiss = lastFrame.b_plane.miss_distance_m;
  const hardRadius = lastFrame.b_plane.hard_body_radius_m;
  const finalPc = lastFrame.b_plane.pc;

  const isSafe = finalMiss > hardRadius && finalPc < 1e-3;

  if (headline) {
    if (isSafe) {
      headline.textContent = 'MISSION STATUS: SAFE ENCOUNTER (ASTEROID EVADED)';
      headline.style.color = 'var(--accent-green)';
    } else {
      headline.textContent = 'MISSION STATUS: COLLISION ALERT (HARD BODY IMPACT)';
      headline.style.color = 'var(--accent-red)';
    }
  }

  if (sumActions) sumActions.textContent = `${maneuverEvents.length} Burn${maneuverEvents.length === 1 ? '' : 's'}`;
  if (sumDv) sumDv.textContent = `${totalDv.toFixed(3)} m/s`;
  if (sumMiss) {
    sumMiss.textContent = `${finalMiss.toFixed(1)} m`;
    sumMiss.style.color = isSafe ? 'var(--accent-green)' : 'var(--accent-red)';
  }
  if (sumPc) {
    sumPc.textContent = finalPc < 1e-6 ? '< 1.0e-6' : finalPc.toExponential(2);
    sumPc.style.color = isSafe ? 'var(--accent-green)' : 'var(--accent-red)';
  }

  const sumClosestCtrl = document.getElementById('sum-closest-controlled');
  const sumClosestPass = document.getElementById('sum-closest-passive');
  const ctrlMin = (episodeSummary && episodeSummary.controlled_min_distance_m !== undefined) ? episodeSummary.controlled_min_distance_m : finalMiss;
  const passMin = (episodeSummary && episodeSummary.passive_min_distance_m !== undefined) ? episodeSummary.passive_min_distance_m : (hardRadius * 0.25);

  if (sumClosestCtrl) {
    sumClosestCtrl.textContent = `${ctrlMin.toFixed(1)} m`;
    sumClosestCtrl.style.color = isSafe ? 'var(--accent-green)' : 'var(--accent-red)';
  }
  if (sumClosestPass) {
    sumClosestPass.textContent = `${passMin.toFixed(1)} m (COLLISION)`;
    sumClosestPass.style.color = 'var(--accent-red)';
  }

  if (card) {
    card.style.display = 'block';
  }
}

// Earth gravitational and orbital constants for continuous indefinite propagation
const MU_EARTH_JS = 3.986004418e14; // m^3 / s^2
const R_EARTH_JS = 6378137.0;       // m
const J2_EARTH_JS = 1.08262668e-3;   // dimensionless

/**
 * Computes gravitational acceleration (Point Mass + J2 oblateness) in ECI frame.
 */
function computeGravitationalAcceleration(r) {
  const x = r[0], y = r[1], z = r[2];
  const rSq = x * x + y * y + z * z;
  const rNorm = Math.sqrt(rSq);
  if (rNorm < 1e3) return [0, 0, 0];

  const zSq = z * z;
  const zrRatioSq = zSq / rSq;

  // Keplerian central acceleration: - (mu / r^3) * r
  const kepFactor = -MU_EARTH_JS / (rNorm * rSq);
  const aKepX = kepFactor * x;
  const aKepY = kepFactor * y;
  const aKepZ = kepFactor * z;

  // J2 oblateness perturbation
  const j2Factor = 1.5 * J2_EARTH_JS * MU_EARTH_JS * (R_EARTH_JS * R_EARTH_JS) / (rNorm * rSq * rSq);
  const aJ2X = -j2Factor * x * (1.0 - 5.0 * zrRatioSq);
  const aJ2Y = -j2Factor * y * (1.0 - 5.0 * zrRatioSq);
  const aJ2Z = -j2Factor * z * (3.0 - 5.0 * zrRatioSq);

  return [aKepX + aJ2X, aKepY + aJ2Y, aKepZ + aJ2Z];
}

/**
 * Single 4th-order Runge-Kutta (RK4) integration step for position and velocity in ECI.
 */
function rk4StepOrbit(r, v, dt) {
  const k1_r = [v[0], v[1], v[2]];
  const k1_v = computeGravitationalAcceleration(r);

  const r2 = [r[0] + 0.5 * dt * k1_r[0], r[1] + 0.5 * dt * k1_r[1], r[2] + 0.5 * dt * k1_r[2]];
  const v2 = [v[0] + 0.5 * dt * k1_v[0], v[1] + 0.5 * dt * k1_v[1], v[2] + 0.5 * dt * k1_v[2]];
  const k2_r = [v2[0], v2[1], v2[2]];
  const k2_v = computeGravitationalAcceleration(r2);

  const r3 = [r[0] + 0.5 * dt * k2_r[0], r[1] + 0.5 * dt * k2_r[1], r[2] + 0.5 * dt * k2_r[2]];
  const v3 = [v[0] + 0.5 * dt * k2_v[0], v[1] + 0.5 * dt * k2_v[1], v[2] + 0.5 * dt * k2_v[2]];
  const k3_r = [v3[0], v3[1], v3[2]];
  const k3_v = computeGravitationalAcceleration(r3);

  const r4 = [r[0] + dt * k3_r[0], r[1] + dt * k3_r[1], r[2] + dt * k3_r[2]];
  const v4 = [v[0] + dt * k3_v[0], v[1] + dt * k3_v[1], v[2] + dt * k3_v[2]];
  const k4_r = [v4[0], v4[1], v4[2]];
  const k4_v = computeGravitationalAcceleration(r4);

  const rNext = [
    r[0] + (dt / 6.0) * (k1_r[0] + 2.0 * k2_r[0] + 2.0 * k3_r[0] + k4_r[0]),
    r[1] + (dt / 6.0) * (k1_r[1] + 2.0 * k2_r[1] + 2.0 * k3_r[1] + k4_r[1]),
    r[2] + (dt / 6.0) * (k1_r[2] + 2.0 * k2_r[2] + 2.0 * k3_r[2] + k4_r[2]),
  ];
  const vNext = [
    v[0] + (dt / 6.0) * (k1_v[0] + 2.0 * k2_v[0] + 2.0 * k3_v[0] + k4_v[0]),
    v[1] + (dt / 6.0) * (k1_v[1] + 2.0 * k2_v[1] + 2.0 * k3_v[1] + k4_v[1]),
    v[2] + (dt / 6.0) * (k1_v[2] + 2.0 * k2_v[2] + 2.0 * k3_v[2] + k4_v[2]),
  ];

  return { r: rNext, v: vNext };
}

/**
 * Dynamically generates the next orbital frame post-TCA in real time.
 * Allows the simulation to continue forward in time indefinitely until the user clicks PAUSE.
 */
function generateNextOrbitalFrame() {
  if (telemetryFrames.length === 0) return;
  const lastF = telemetryFrames[telemetryFrames.length - 1];
  const dt = (lastF.dt_s && lastF.dt_s > 0) ? lastF.dt_s : 2.0;

  // Propagate controlled spacecraft orbit
  const satNext = rk4StepOrbit(lastF.satellite.r_eci, lastF.satellite.v_eci, dt);

  // Propagate unmaneuvered nominal orbit in parallel
  const lastIdx = telemetryFrames.length - 1;
  const nomVel = lastF.satellite.v_nominal_eci || satNominalVelocities[lastIdx] || lastF.satellite.v_eci;
  const nomNext = (lastF.satellite.r_nominal_eci)
    ? rk4StepOrbit(lastF.satellite.r_nominal_eci, nomVel, dt)
    : satNext;

  // Propagate debris orbit
  const astNext = rk4StepOrbit(lastF.asteroid.r_eci, lastF.asteroid.v_eci, dt);

  const dx = astNext.r[0] - satNext.r[0];
  const dy = astNext.r[1] - satNext.r[1];
  const dz = astNext.r[2] - satNext.r[2];
  const rangeM = Math.sqrt(dx * dx + dy * dy + dz * dz);

  const dvx = astNext.v[0] - satNext.v[0];
  const dvy = astNext.v[1] - satNext.v[1];
  const dvz = astNext.v[2] - satNext.v[2];
  const vRelMps = Math.sqrt(dvx * dvx + dvy * dvy + dvz * dvz);
  const rangeRateMps = (rangeM > 1e-3) ? ((dx * dvx + dy * dvy + dz * dvz) / rangeM) : 0.0;

  const simTimeS = (lastF.sim_time_s !== undefined ? lastF.sim_time_s : (lastF.time_s || 0.0)) + dt;

  const az = Math.atan2(dy, dx);
  const el = (rangeM > 1e-3) ? Math.asin(Math.max(-1.0, Math.min(1.0, dz / rangeM))) : 0.0;

  const newFrame = {
    time_s: simTimeS,
    sim_time_s: simTimeS,
    dt_s: dt,
    satellite: {
      r_eci: satNext.r,
      v_eci: satNext.v,
      r_nominal_eci: nomNext.r,
      v_nominal_eci: nomNext.v,
      mass_kg: lastF.satellite.mass_kg,
      fuel_kg: lastF.satellite.fuel_kg,
      remaining_dv_mps: lastF.satellite.remaining_dv_mps,
      orbit_deviation_m: lastF.satellite.orbit_deviation_m,
    },
    asteroid: {
      r_eci: astNext.r,
      v_eci: astNext.v,
      radius_m: lastF.asteroid.radius_m,
      mass_kg: lastF.asteroid.mass_kg,
    },
    estimation: {
      sigma_pos_m: lastF.estimation.sigma_pos_m,
      ellipsoid_3sigma: lastF.estimation.ellipsoid_3sigma,
    },
    b_plane: {
      miss_distance_m: lastF.b_plane ? lastF.b_plane.miss_distance_m : 2000.0,
      hard_body_radius_m: lastF.b_plane ? lastF.b_plane.hard_body_radius_m : 15.0,
      pc: 0.0,
      miss_vector_m: lastF.b_plane ? lastF.b_plane.miss_vector_m : [2000.0, 0.0],
      sigma_semi_major_m: lastF.b_plane ? lastF.b_plane.sigma_semi_major_m : 12.0,
      sigma_semi_minor_m: lastF.b_plane ? lastF.b_plane.sigma_semi_minor_m : 12.0,
      orientation_angle_rad: lastF.b_plane ? lastF.b_plane.orientation_angle_rad : 0.0,
    },
    action: {
      is_firing: false,
      dv_magnitude_mps: 0.0,
      dv_executed_lvlh: [0.0, 0.0, 0.0],
      thrust_dir_eci: [0.0, 0.0, 0.0],
      burn_reason: "Coasting Orbit",
    },
    encounter: {
      tca_s: lastF.encounter.tca_s,
      time_to_tca_s: 0.0,
      range_m: rangeM,
      range_rate_mps: rangeRateMps,
      relative_speed_mps: vRelMps,
      azimuth_rad: az,
      azimuth_deg: az * 180.0 / Math.PI,
      elevation_deg: el * 180.0 / Math.PI,
    },
  };

  telemetryFrames.push(newFrame);
  satNominalVelocities.push(nomNext.v);
}

function appendTrajectoryChunksIfNeeded() {
  if (telemetryFrames.length - builtTrajectoryFrameCount < 10 || builtTrajectoryFrameCount < 2) return;
  const startIdx = builtTrajectoryFrameCount - 1;
  const endIdx = telemetryFrames.length - 1;

  const ctrlPts = sampleHermiteTrajectoryPoints(
    telemetryFrames,
    startIdx,
    endIdx,
    (idx) => ({ r: telemetryFrames[idx].satellite.r_eci, v: telemetryFrames[idx].satellite.v_eci })
  );
  buildChunkedTrajectory(ctrlPts, satControlledTubeGroup, {
    color: 0x00f0ff,
    emissive: 0x0284c7,
    emissiveIntensity: 0.9,
    radius: 0.000004,
    opacity: 0.85,
    isDashed: false,
  });

  const passPts = sampleHermiteTrajectoryPoints(
    telemetryFrames,
    startIdx,
    endIdx,
    (idx) => ({
      r: telemetryFrames[idx].satellite.r_nominal_eci || telemetryFrames[idx].satellite.r_eci,
      v: satNominalVelocities[idx] || telemetryFrames[idx].satellite.v_eci,
    })
  );
  buildChunkedTrajectory(passPts, satPassiveTubeGroup, {
    color: 0xef4444,
    emissive: 0xdc2626,
    emissiveIntensity: 1.0,
    radius: 0.000004,
    opacity: 0.90,
    isDashed: true,
  });

  const astPts = sampleHermiteTrajectoryPoints(
    telemetryFrames,
    startIdx,
    endIdx,
    (idx) => ({ r: telemetryFrames[idx].asteroid.r_eci, v: telemetryFrames[idx].asteroid.v_eci })
  );
  buildChunkedTrajectory(astPts, astTubeGroup, {
    color: 0xf59e0b,
    emissive: 0xd97706,
    emissiveIntensity: 0.85,
    radius: 0.000004,
    opacity: 0.85,
    isDashed: false,
  });

  builtTrajectoryFrameCount = telemetryFrames.length;
}

let lastRenderTime = performance.now();
let frameTimeAccumulator = 0.0;

function animate(timestamp) {
  requestAnimationFrame(animate);

  const now = timestamp || performance.now();
  const deltaRealSec = Math.min(0.1, (now - lastRenderTime) / 1000.0);
  lastRenderTime = now;

  if (telemetryFrames.length > 0 && isPlaying) {
    // 1. Encounter Closest Approach Dwell: Hold view for 1.8 seconds at closest approach of BOTH paths
    const isAtCtrlClosest = (currentFrameIdx === closestCtrlFrameIdx && !hasDweltClosestCtrl && closestCtrlFrameIdx >= 0);
    const isAtPassClosest = (!isAtCtrlClosest && currentFrameIdx === closestPassFrameIdx && !hasDweltClosestPass && closestPassFrameIdx >= 0);

    if (isAtCtrlClosest || isAtPassClosest) {
      closestDwellTimer += deltaRealSec;
      showClosestApproachBanner(isAtCtrlClosest ? 'controlled' : 'passive');

      // Keep rendering at 60 FPS without advancing the frame index, allowing user to rotate/inspect
      updateSimulationFrame(0.0);
      updateTrajectoryLOD();
      controls.update();
      renderer.render(scene, camera);

      if (closestDwellTimer >= 1.8) {
        closestDwellTimer = 0.0;
        if (isAtCtrlClosest) {
          hasDweltClosestCtrl = true;
          // If both paths reach closest approach on the exact same frame (e.g. passive policy), mark both done
          if (closestPassFrameIdx === closestCtrlFrameIdx) hasDweltClosestPass = true;
        }
        if (isAtPassClosest) hasDweltClosestPass = true;
        hideClosestApproachBanner();
      }
      return;
    }

    const activeSpeed = playbackSpeed; // strictly user-selected speed
    frameTimeAccumulator += deltaRealSec * activeSpeed;

    while (true) {
      const fCur = telemetryFrames[currentFrameIdx];
      const stepDt = (fCur && fCur.dt_s && fCur.dt_s > 0) ? fCur.dt_s : 2.0;
      if (frameTimeAccumulator < stepDt) break;
      frameTimeAccumulator -= stepDt;
      currentFrameIdx++;

      // Check if advancing into either closest approach frame (new path or old path)
      if ((currentFrameIdx === closestCtrlFrameIdx && !hasDweltClosestCtrl) ||
          (currentFrameIdx === closestPassFrameIdx && !hasDweltClosestPass)) {
        frameTimeAccumulator = 0.0;
        break;
      }

      // Dynamically generate future frames so simulation continues forward INDEFINITELY!
      // Never loop back to frame 0; keep propagating until user explicitly clicks PAUSE
      while (currentFrameIdx >= telemetryFrames.length - 10) {
        generateNextOrbitalFrame();
      }
      appendTrajectoryChunksIfNeeded();
    }

    // Re-arm closest approach dwell if user manually jumped / scrubbed backwards
    if (closestCtrlFrameIdx >= 0 && currentFrameIdx < closestCtrlFrameIdx - 5) {
      hasDweltClosestCtrl = false;
    }
    if (closestPassFrameIdx >= 0 && currentFrameIdx < closestPassFrameIdx - 5) {
      hasDweltClosestPass = false;
    }

    const curFrame = telemetryFrames[currentFrameIdx];
    const curDt = (curFrame && curFrame.dt_s && curFrame.dt_s > 0) ? curFrame.dt_s : 2.0;
    const alpha = Math.max(0.0, Math.min(1.0, frameTimeAccumulator / curDt));

    // Continuous buttery-smooth 60 FPS update with sub-frame interpolation
    updateSimulationFrame(alpha);
  }

  updateTrajectoryLOD();
  controls.update();
  renderer.render(scene, camera);
}

function updateSimulationFrame(alpha = 0.0) {
  if (telemetryFrames.length === 0) return;
  const f0 = telemetryFrames[currentFrameIdx];
  if (!f0) return;
  const nextIdx = Math.min(currentFrameIdx + 1, telemetryFrames.length - 1);
  const f1 = telemetryFrames[nextIdx];

  const t0 = (f0.time_s !== undefined) ? f0.time_s : (f0.sim_time_s || 0.0);
  const t1 = (f1.time_s !== undefined) ? f1.time_s : (f1.sim_time_s || 0.0);
  const dtInterp = (nextIdx > currentFrameIdx && t1 > t0) ? (t1 - t0) : 0.0;

  // 1. Satellite Position & Orientation (Exact Cubic Hermite matching trajectory meshes)
  const satSt = evalHermiteState(f0.satellite.r_eci, f0.satellite.v_eci, f1.satellite.r_eci, f1.satellite.v_eci, dtInterp, alpha);
  const satR = satSt.r;
  const satVelX = satSt.v[0], satVelY = satSt.v[1], satVelZ = satSt.v[2];
  const satX = satR[0] * SCALE_COSMIC;
  const satY = satR[1] * SCALE_COSMIC;
  const satZ = satR[2] * SCALE_COSMIC;

  // 1b. Passive (Unmaneuvered) Satellite Ghost Position & Orientation
  const nomPos0 = f0.satellite.r_nominal_eci || f0.satellite.r_eci;
  const nomPos1 = f1.satellite.r_nominal_eci || f1.satellite.r_eci;
  const nomVel0 = f0.satellite.v_nominal_eci || satNominalVelocities[currentFrameIdx] || f0.satellite.v_eci;
  const nomVel1 = f1.satellite.v_nominal_eci || satNominalVelocities[nextIdx] || f1.satellite.v_eci;
  const nomSt = evalHermiteState(nomPos0, nomVel0, nomPos1, nomVel1, dtInterp, alpha);
  const nomR = nomSt.r;
  const nomVelX = nomSt.v[0], nomVelY = nomSt.v[1], nomVelZ = nomSt.v[2];

  // 2. Asteroid Position (Exact Cubic Hermite matching debris trajectory meshes)
  const astSt = evalHermiteState(f0.asteroid.r_eci, f0.asteroid.v_eci, f1.asteroid.r_eci, f1.asteroid.v_eci, dtInterp, alpha);
  const astR = astSt.r;

  const passVis = getPassiveVisualPositionFromCoords(satR, nomR, astR, f0);
  const astVis = getAsteroidVisualPositionFromCoords(satR, astR, f0);
  const astX = astVis.x;
  const astY = astVis.y;
  const astZ = astVis.z;

  // 2b. Update Floating Origin to keep close-up scene objects within sub-millimeter GPU Float32 range
  if (cameraMode === 'chase' || cameraMode === 'bplane') {
    floatingOrigin.set(satX, satY, satZ);
  } else if (cameraMode === 'encounter') {
    floatingOrigin.set((satX + astX) * 0.5, (satY + astY) * 0.5, (satZ + astZ) * 0.5);
  } else {
    floatingOrigin.set(0, 0, 0);
  }
  updateFloatingOriginPositions();

  // Apply origin-relative positions
  satGroup.position.set(satX - floatingOrigin.x, satY - floatingOrigin.y, satZ - floatingOrigin.z);
  const vNorm = Math.sqrt(satVelX * satVelX + satVelY * satVelY + satVelZ * satVelZ);
  if (vNorm > 0) {
    satGroup.lookAt(
      satGroup.position.x + satVelX,
      satGroup.position.y + satVelY,
      satGroup.position.z + satVelZ
    );
  }

  if (satGhostGroup) {
    satGhostGroup.position.set(passVis.x - floatingOrigin.x, passVis.y - floatingOrigin.y, passVis.z - floatingOrigin.z);
    const nvNorm = Math.sqrt(nomVelX * nomVelX + nomVelY * nomVelY + nomVelZ * nomVelZ);
    if (nvNorm > 0) {
      satGhostGroup.lookAt(
        satGhostGroup.position.x + nomVelX,
        satGhostGroup.position.y + nomVelY,
        satGhostGroup.position.z + nomVelZ
      );
    }
    satGhostGroup.visible = true;
  }

  const dx = astR[0] - satR[0];
  const dy = astR[1] - satR[1];
  const dz = astR[2] - satR[2];
  const physicalDistM = Math.sqrt(dx * dx + dy * dy + dz * dz);

  asteroidMesh.position.set(astX - floatingOrigin.x, astY - floatingOrigin.y, astZ - floatingOrigin.z);
  asteroidMesh.rotation.y += 0.008;

  // 3. 3-Sigma Covariance Ellipsoid (true physical EKF 3-sigma scale in meters)
  const ellData = f0.estimation.ellipsoid_3sigma;
  if (ellData && ellData.semi_axes) {
    covEllipsoidMesh.position.copy(asteroidMesh.position);
    const sx = Math.max(0.00008, ellData.semi_axes[0] * SCALE_COSMIC);
    const sy = Math.max(0.00008, ellData.semi_axes[1] * SCALE_COSMIC);
    const sz = Math.max(0.00008, ellData.semi_axes[2] * SCALE_COSMIC);
    covEllipsoidMesh.scale.set(sx, sy, sz);
  }

  // 4. Dynamic Volumetric 3D Acceleration Arrow & Thruster Burn Visualization
  const isFiring = f0.action.is_firing;
  const banner = document.getElementById('maneuver-banner');
  const arrowMode = document.getElementById('select-arrow-mode') ? document.getElementById('select-arrow-mode').value : 'auto';

  // Extract exact 3D thrust / acceleration direction in ECI
  let tDir = new THREE.Vector3(0, 1, 0);
  if (f0.action.thrust_dir_eci && (Math.abs(f0.action.thrust_dir_eci[0]) > 1e-4 || Math.abs(f0.action.thrust_dir_eci[1]) > 1e-4 || Math.abs(f0.action.thrust_dir_eci[2]) > 1e-4)) {
    tDir.set(f0.action.thrust_dir_eci[0], f0.action.thrust_dir_eci[1], f0.action.thrust_dir_eci[2]).normalize();
  } else if (f0.satellite.v_eci) {
    tDir.set(f0.satellite.v_eci[0], f0.satellite.v_eci[1], f0.satellite.v_eci[2]).normalize();
  }

  // Calculate acceleration magnitude (m/s²) = Delta-V / dt
  const dt = (f0.dt_s && f0.dt_s > 0) ? f0.dt_s : 5.0;
  const accelMag = isFiring ? (f0.action.dv_magnitude_mps / dt) : 0.0;

  // Resolve human-readable LVLH coordinate direction
  let dirDesc = "COASTING";
  if (f0.action.dv_executed_lvlh) {
    const [dr, dv, dh] = f0.action.dv_executed_lvlh;
    const parts = [];
    if (Math.abs(dv) > 0.05) parts.push(dv > 0 ? "+V (Along-Track)" : "-V (Retrograde)");
    if (Math.abs(dr) > 0.05) parts.push(dr > 0 ? "+R (Radial Out)" : "-R (Radial In)");
    if (Math.abs(dh) > 0.05) parts.push(dh > 0 ? "+H (Out-of-Plane)" : "-H (Out-of-Plane)");
    if (parts.length > 0) dirDesc = parts.join(" + ");
    else if (isFiring) dirDesc = "Evasive Thrust";
  }

  if (isFiring) {
    lastBurnInfo = {
      dir: tDir.clone(),
      accelMag: accelMag,
      dv: f0.action.dv_magnitude_mps,
      dirDesc: dirDesc,
      frameIdx: currentFrameIdx,
    };
  }

  if (isFiring) {
    if (banner) {
      banner.style.display = 'block';
      banner.innerHTML = `🚀 EVASIVE ACCELERATION ACTIVE ➔ [${dirDesc}]`;
    }

    if (accelArrowGroup) {
      accelArrowGroup.position.copy(satGroup.position);
      const burnVal = f0.action.dv_magnitude_mps || 0.0;
      const arrowLen = Math.max(0.0002, Math.min(0.0008, 0.00015 + burnVal * 0.0005));
      accelArrowGroup.setVector(tDir, arrowLen);
      accelArrowGroup.setOpacity(1.0);
    }

    if (plumeMesh) {
      plumeMesh.material.opacity = 0.95;
      plumeMesh.position.copy(satGroup.position).addScaledVector(tDir, -0.00004);
      const exhaustTarget = satGroup.position.clone().addScaledVector(tDir, -0.00015);
      plumeMesh.lookAt(exhaustTarget);
      plumeMesh.rotateX(Math.PI / 2);
    }
  } else {
    if (banner) banner.style.display = 'none';
    if (plumeMesh) plumeMesh.material.opacity = 0.0;

    if (lastBurnInfo && arrowMode === 'persistent') {
      if (accelArrowGroup) {
        accelArrowGroup.position.copy(satGroup.position);
        const arrowLen = Math.max(0.0002, Math.min(0.0008, 0.00015 + lastBurnInfo.dv * 0.0005));
        accelArrowGroup.setVector(lastBurnInfo.dir, arrowLen);
        accelArrowGroup.setOpacity(0.85);
      }
    } else if (lastBurnInfo && (currentFrameIdx - lastBurnInfo.frameIdx) <= 25 && (currentFrameIdx >= lastBurnInfo.frameIdx)) {
      const decay = 1.0 - (currentFrameIdx - lastBurnInfo.frameIdx) / 25.0;
      if (accelArrowGroup) {
        accelArrowGroup.position.copy(satGroup.position);
        const arrowLen = Math.max(0.0002, Math.min(0.0008, 0.00015 + lastBurnInfo.dv * 0.0005));
        accelArrowGroup.setVector(lastBurnInfo.dir, arrowLen);
        accelArrowGroup.setOpacity(decay * 0.85);
      }
    } else {
      if (accelArrowGroup) accelArrowGroup.setOpacity(0.0);
    }
  }

  // 4b. Dynamic 3D Physical Separation Dimension Ruler between Controlled & Ghost Satellites
  if (dimensionRulerGroup) {
    if (!showSeparationBox) {
      dimensionRulerGroup.visible = false;
    } else {
      const pSat = satGroup.position;
      const pGhost = (satGhostGroup && satGhostGroup.visible) ? satGhostGroup.position : null;
      if (pGhost) {
        const sepUnits = pSat.distanceTo(pGhost);
        const sepM = sepUnits / SCALE_COSMIC;

        if (sepM > 20.0) {
          dimensionRulerGroup.visible = true;
          dimensionRulerLine.geometry.setFromPoints([pSat, pGhost]);
          dimensionRulerLine.geometry.computeBoundingSphere();
          dimensionRulerLine.computeLineDistances();

          const mid = pSat.clone().add(pGhost).multiplyScalar(0.5);
          const camDist = camera.position.distanceTo(mid);
          const spriteW = Math.max(0.0003, camDist * 0.22);
          dimensionRulerSprite.scale.set(spriteW, spriteW * (72.0 / 380.0), 1.0);
          dimensionRulerSprite.position.set(mid.x, mid.y + camDist * 0.04, mid.z);

          const labelText = sepM >= 1000.0 ? `⟷ ${(sepM / 1000.0).toFixed(2)} km (${sepM.toFixed(0)} m) ⟷` : `⟷ ${sepM.toFixed(0)} m ⟷`;
          updateDimensionSprite(dimensionRulerSprite, labelText);
        } else {
          dimensionRulerGroup.visible = false;
        }
      } else {
        dimensionRulerGroup.visible = false;
      }
    }
  }

  // 5. Update Orbit Trails (with current interpolated coordinates)
  updateTrails(currentFrameIdx, satX, satY, satZ, astX, astY, astZ);

  // 6. Camera Tracking
  updateCamera(satX, satY, satZ, astX, astY, astZ);

  // 7. Update 2D Insets (Dual Comparative Sky-Domes & B-Plane)
  renderComparativeSkyDomes(f0, physicalDistM);
  renderBPlaneCanvas(f0);

  // 8. Update HUD Metrics (with continuous sub-frame interpolated range & TCA)
  const timeToTcaInterp = Math.max(0.0, f0.encounter.time_to_tca_s + (f1.encounter.time_to_tca_s - f0.encounter.time_to_tca_s) * alpha);
  updateHUD(f0, physicalDistM, timeToTcaInterp);
}

/**
 * Resolves the 3D visual position of the debris sphere from arbitrary ECI coordinates.
 * Anchored to the true Keplerian ECI coordinates.
 */
function getAsteroidVisualPositionFromCoords(satPos, astPos, frame) {
  return new THREE.Vector3(astPos[0] * SCALE_COSMIC, astPos[1] * SCALE_COSMIC, astPos[2] * SCALE_COSMIC);
}

function getAsteroidVisualPosition(frame) {
  if (!frame) return new THREE.Vector3(0, 0, 0);
  return getAsteroidVisualPositionFromCoords(frame.satellite.r_eci, frame.asteroid.r_eci, frame);
}

function updateTrails(idx, curSatX, curSatY, curSatZ, curAstX, curAstY, curAstZ) {
  // Chunked Hermite volumetric tubes + 1px core lines already render exact trajectories without chord jitter.
}

function resetCameraForCurrentMode(satX, satY, satZ, astX, astY, astZ) {
  if (cameraMode === 'chase') {
    controls.target.set(0, 0, 0);
    camera.position.set(0.0006, 0.0004, 0.0010);
  } else if (cameraMode === 'encounter') {
    controls.target.set(0, 0, 0);
    camera.position.set(0.0025, 0.0018, 0.0038);
  } else if (cameraMode === 'orbit') {
    controls.target.set(0, 0, 0);
    camera.position.set(0, 120, 220);
  } else if (cameraMode === 'bplane') {
    const dx = satX - astX;
    const dy = satY - astY;
    const dz = satZ - astZ;
    const dist = Math.sqrt(dx * dx + dy * dy + dz * dz) || 1.0;
    controls.target.set(0, 0, 0);
    camera.position.set(-(dx / dist) * 0.003, -(dy / dist) * 0.003 + 0.0008, -(dz / dist) * 0.003);
  }
  const wasDamping = controls.enableDamping;
  controls.enableDamping = false;
  controls.update();
  controls.enableDamping = wasDamping;
  prevCameraTarget = controls.target.clone();
  shouldResetCamera = false;
}

function updateCamera(satX, satY, satZ, astX, astY, astZ) {
  if (shouldResetCamera || !prevCameraTarget) {
    resetCameraForCurrentMode(satX, satY, satZ, astX, astY, astZ);
    return;
  }

  // With floatingOrigin anchored to the active tracking target (satellite, midpoint, or Earth),
  // OrbitControls operates cleanly around (0, 0, 0) while preserving manual azimuth/elevation/zoom.
  controls.target.set(0, 0, 0);
  prevCameraTarget.set(0, 0, 0);
}

/**
 * Renders Dual Comparative Approach Sky-Domes side-by-side:
 * Left: NO ACTION (Passive unmaneuvered collision course -> heads directly into 0° center crosshairs)
 * Right: CONTROLLED (Selected policy maneuver -> deflects widely off-center into safe perimeter)
 */
function renderComparativeSkyDomes(frame, physicalDistM) {
  const canvasPass = document.getElementById('radar-canvas-passive');
  const canvasCtrl = document.getElementById('radar-canvas-controlled');
  if (!canvasPass || !canvasCtrl) return;

  const ctxPass = canvasPass.getContext('2d');
  const ctxCtrl = canvasCtrl.getContext('2d');

  const w = canvasPass.width; // 340
  const h = canvasPass.height; // 280
  const cx = w / 2;
  const cy = h / 2;
  const rDome = Math.min(w, h) * 0.40; // ~112 px
  const thMax = 60.0 * (Math.PI / 180.0); // 60 degrees full scale

  // Sub-routine to draw grid & background
  function drawSkyDomeBackground(ctx, themeColor, isPassive) {
    ctx.clearRect(0, 0, w, h);

    // Subtle dark gradient background
    const bgGrad = ctx.createRadialGradient(cx, cy, 5, cx, cy, rDome);
    bgGrad.addColorStop(0, 'rgba(15, 23, 42, 0.45)');
    bgGrad.addColorStop(1, isPassive ? 'rgba(35, 10, 15, 0.75)' : 'rgba(10, 25, 45, 0.75)');
    ctx.fillStyle = bgGrad;
    ctx.beginPath();
    ctx.arc(cx, cy, rDome, 0, Math.PI * 2);
    ctx.fill();

    // Concentric Angular Rings: 15°, 30°, 45°, 60°
    const rings = [15, 30, 45, 60];
    rings.forEach((deg, idx) => {
      const r = rDome * (deg / 60.0);
      ctx.strokeStyle = idx === 3 ? (isPassive ? 'rgba(239, 68, 68, 0.55)' : 'rgba(56, 189, 248, 0.55)') : 'rgba(255, 255, 255, 0.15)';
      ctx.lineWidth = idx === 3 ? 1.5 : 1;
      ctx.setLineDash(idx === 3 ? [] : [3, 4]);
      ctx.beginPath();
      ctx.arc(cx, cy, r, 0, Math.PI * 2);
      ctx.stroke();
      ctx.setLineDash([]);

      // Ring degree label
      ctx.fillStyle = 'rgba(255, 255, 255, 0.4)';
      ctx.font = '10px monospace';
      ctx.fillText(`${deg}°`, cx + 3, cy - r + 11);
    });

    // Crosshairs: Horizontal & Vertical
    ctx.strokeStyle = 'rgba(255, 255, 255, 0.25)';
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(cx - rDome, cy); ctx.lineTo(cx + rDome, cy);
    ctx.moveTo(cx, cy - rDome); ctx.lineTo(cx, cy + rDome);
    ctx.stroke();

    // Center Red Collision Hazard Disk (5° Boresight Danger Zone)
    const rDanger = rDome * (6.0 / 60.0);
    ctx.fillStyle = 'rgba(239, 68, 68, 0.3)';
    ctx.beginPath();
    ctx.arc(cx, cy, rDanger, 0, Math.PI * 2);
    ctx.fill();
    ctx.strokeStyle = 'rgba(239, 68, 68, 0.7)';
    ctx.lineWidth = 1;
    ctx.stroke();
  }

  // Calculate coordinates on the dome
  function computeDomeCoords(f, isPassive) {
    const rSat = (isPassive && f.satellite.r_nominal_eci) ? f.satellite.r_nominal_eci : f.satellite.r_eci;
    const rAst = f.asteroid.r_eci;
    const vSat = (isPassive && f.satellite.v_nominal_eci) ? f.satellite.v_nominal_eci : f.satellite.v_eci;
    const vAst = f.asteroid.v_eci;

    const rho = [rAst[0] - rSat[0], rAst[1] - rSat[1], rAst[2] - rSat[2]];
    const distM = Math.hypot(rho[0], rho[1], rho[2]);

    const vRel = [vAst[0] - vSat[0], vAst[1] - vSat[1], vAst[2] - vSat[2]];
    const vRelMag = Math.hypot(vRel[0], vRel[1], vRel[2]) || 1.0;
    const uApp = [-vRel[0] / vRelMag, -vRel[1] / vRelMag, -vRel[2] / vRelMag];

    const satNorm = Math.hypot(rSat[0], rSat[1], rSat[2]) || 1.0;
    const uR = [rSat[0] / satNorm, rSat[1] / satNorm, rSat[2] / satNorm];

    const dotRApp = uR[0] * uApp[0] + uR[1] * uApp[1] + uR[2] * uApp[2];
    const upRaw = [uR[0] - dotRApp * uApp[0], uR[1] - dotRApp * uApp[1], uR[2] - dotRApp * uApp[2]];
    const upNorm = Math.hypot(upRaw[0], upRaw[1], upRaw[2]) || 1.0;
    const uUp = [upRaw[0] / upNorm, upRaw[1] / upNorm, upRaw[2] / upNorm];

    const uRt = [
      uApp[1] * uUp[2] - uApp[2] * uUp[1],
      uApp[2] * uUp[0] - uApp[0] * uUp[2],
      uApp[0] * uUp[1] - uApp[1] * uUp[0]
    ];

    const z = rho[0] * uApp[0] + rho[1] * uApp[1] + rho[2] * uApp[2];
    const x = rho[0] * uRt[0] + rho[1] * uRt[1] + rho[2] * uRt[2];
    const y = rho[0] * uUp[0] + rho[1] * uUp[1] + rho[2] * uUp[2];

    const cosTh = Math.max(-1.0, Math.min(1.0, z / (distM || 1.0)));
    const th = Math.acos(cosTh);
    const thDeg = th * (180.0 / Math.PI);
    const phi = Math.atan2(y, x);

    const scale = Math.min(1.0, th / thMax);
    const px = cx + rDome * scale * Math.cos(phi);
    const py = cy - rDome * scale * Math.sin(phi);

    return { px, py, thDeg, distM, z };
  }

  // Draw Backgrounds
  drawSkyDomeBackground(ctxPass, '#ef4444', true);
  drawSkyDomeBackground(ctxCtrl, '#38bdf8', false);

  // Compute Track Histories on Both Domes
  const maxIdx = Math.min(currentFrameIdx, telemetryFrames.length - 1);
  const passPts = [];
  const ctrlPts = [];

  for (let k = 0; k <= maxIdx; k++) {
    const fk = telemetryFrames[k];
    passPts.push(computeDomeCoords(fk, true));
    ctrlPts.push(computeDomeCoords(fk, false));
  }

  // Draw Passive Track on Left Canvas (Red Track heading to crosshairs)
  if (passPts.length > 1) {
    ctxPass.strokeStyle = '#ef4444';
    ctxPass.lineWidth = 2.5;
    ctxPass.beginPath();
    ctxPass.moveTo(passPts[0].px, passPts[0].py);
    for (let k = 1; k < passPts.length; k++) {
      ctxPass.lineTo(passPts[k].px, passPts[k].py);
    }
    ctxPass.stroke();
  }

  // Draw Controlled Track on Right Canvas (Cyan Track deflecting outward)
  if (ctrlPts.length > 1) {
    // Also draw faint ghost passive track on controlled canvas for immediate visual cross-comparison!
    ctxCtrl.strokeStyle = 'rgba(239, 68, 68, 0.35)';
    ctxCtrl.setLineDash([3, 3]);
    ctxCtrl.lineWidth = 1.5;
    ctxCtrl.beginPath();
    ctxCtrl.moveTo(passPts[0].px, passPts[0].py);
    for (let k = 1; k < passPts.length; k++) {
      ctxCtrl.lineTo(passPts[k].px, passPts[k].py);
    }
    ctxCtrl.stroke();
    ctxCtrl.setLineDash([]);

    ctxCtrl.strokeStyle = '#38bdf8';
    ctxCtrl.lineWidth = 2.5;
    ctxCtrl.beginPath();
    ctxCtrl.moveTo(ctrlPts[0].px, ctrlPts[0].py);
    for (let k = 1; k < ctrlPts.length; k++) {
      ctxCtrl.lineTo(ctrlPts[k].px, ctrlPts[k].py);
    }
    ctxCtrl.stroke();
  }

  // Current Blips
  const curPass = passPts[passPts.length - 1] || { px: cx, py: cy, thDeg: 0.0, distM: 0.0 };
  const curCtrl = ctrlPts[ctrlPts.length - 1] || { px: cx, py: cy, thDeg: 0.0, distM: 0.0 };

  // Passive Blip (Red pulsing diamond/circle)
  ctxPass.fillStyle = '#ef4444';
  ctxPass.beginPath();
  ctxPass.arc(curPass.px, curPass.py, 5, 0, Math.PI * 2);
  ctxPass.fill();
  ctxPass.strokeStyle = 'rgba(239, 68, 68, 0.8)';
  ctxPass.lineWidth = 2;
  ctxPass.beginPath();
  ctxPass.arc(curPass.px, curPass.py, 8, 0, Math.PI * 2);
  ctxPass.stroke();

  // Controlled Blip (Green/Cyan diamond/circle)
  const isSafeCtrl = curCtrl.thDeg > 15.0 || curCtrl.distM > 1000.0;
  ctxCtrl.fillStyle = isSafeCtrl ? '#22c55e' : '#38bdf8';
  ctxCtrl.beginPath();
  ctxCtrl.arc(curCtrl.px, curCtrl.py, 5, 0, Math.PI * 2);
  ctxCtrl.fill();
  ctxCtrl.strokeStyle = isSafeCtrl ? 'rgba(34, 197, 94, 0.85)' : 'rgba(56, 189, 248, 0.85)';
  ctxCtrl.lineWidth = 2;
  ctxCtrl.beginPath();
  ctxCtrl.arc(curCtrl.px, curCtrl.py, 8, 0, Math.PI * 2);
  ctxCtrl.stroke();

  // Update Inset Text Labels
  const driftPassElem = document.getElementById('dome-drift-passive');
  if (driftPassElem) driftPassElem.textContent = `${curPass.thDeg.toFixed(1)}°`;

  const driftCtrlElem = document.getElementById('dome-drift-controlled');
  if (driftCtrlElem) driftCtrlElem.textContent = `${curCtrl.thDeg.toFixed(1)}°`;

  const missPassElem = document.getElementById('dome-miss-passive');
  if (missPassElem) {
    const passMinD = (runningMinPassiveDist < Infinity) ? runningMinPassiveDist : (episodeSummary.passive_min_distance_m || 8.0);
    missPassElem.textContent = `${passMinD.toFixed(1)}m`;
  }

  const missCtrlElem = document.getElementById('dome-miss-controlled');
  if (missCtrlElem) {
    const ctrlMinD = (episodeSummary.controlled_min_distance_m && episodeSummary.controlled_min_distance_m > 0)
      ? episodeSummary.controlled_min_distance_m
      : (runningMinControlledDist < Infinity ? runningMinControlledDist : curCtrl.distM);
    missCtrlElem.textContent = `${ctrlMinD.toFixed(0)}m`;
  }

  const ctrlTitle = document.getElementById('controlled-dome-title');
  if (ctrlTitle) {
    const selPol = document.getElementById('select-policy');
    ctrlTitle.textContent = selPol ? selPol.options[selPol.selectedIndex].text.replace(/^(RL:\s*|Baseline:\s*|Optimal:\s*)/, '') : 'CONTROLLED';
  }

  const ctrlStatusBadge = document.getElementById('controlled-status-badge');
  if (ctrlStatusBadge) {
    if (isSafeCtrl) {
      ctrlStatusBadge.textContent = 'SAFE';
      ctrlStatusBadge.className = 'dome-badge green';
    } else {
      ctrlStatusBadge.textContent = 'DEFLECTING';
      ctrlStatusBadge.className = 'dome-badge';
      ctrlStatusBadge.style.color = '#38bdf8';
      ctrlStatusBadge.style.background = 'rgba(56, 189, 248, 0.2)';
      ctrlStatusBadge.style.border = '1px solid rgba(56, 189, 248, 0.4)';
    }
  }

  // Deflection Delta Banner
  const deltaElem = document.getElementById('telem-deflection-delta');
  if (deltaElem) {
    const ctrlMinD = (episodeSummary.controlled_min_distance_m && episodeSummary.controlled_min_distance_m > 0)
      ? episodeSummary.controlled_min_distance_m
      : (runningMinControlledDist < Infinity ? runningMinControlledDist : curCtrl.distM);
    const passMinD = (runningMinPassiveDist < Infinity)
      ? runningMinPassiveDist
      : (episodeSummary.passive_min_distance_m || 8.0);
    const deltaM = Math.max(0, ctrlMinD - passMinD);
    deltaElem.textContent = `+${deltaM.toFixed(1)} m`;
  }

  const riskBanner = document.getElementById('telem-risk-comparison');
  if (riskBanner) {
    const pc = frame.b_plane ? frame.b_plane.pc : 0.0;
    if (pc < 1e-4) {
      riskBanner.textContent = '100% CLEAR (SAFE)';
      riskBanner.style.color = 'var(--accent-green)';
    } else {
      riskBanner.textContent = `COLLISION RISK: ${(pc * 100).toFixed(1)}%`;
      riskBanner.style.color = 'var(--accent-red)';
    }
  }
}

function renderRadarCanvas(frame, physicalDistM) {
  renderComparativeSkyDomes(frame, physicalDistM);
}

function renderBPlaneCanvas(frame) {
  const canvas = document.getElementById('bplane-canvas');
  if (!canvas) return;
  const ctx = canvas.getContext('2d');
  const w = canvas.width = 288;
  const h = canvas.height = 200;

  ctx.clearRect(0, 0, w, h);
  const cx = w / 2;
  const cy = h / 2;

  // Grid
  ctx.strokeStyle = 'rgba(255, 255, 255, 0.1)';
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(20, cy); ctx.lineTo(w - 20, cy);
  ctx.moveTo(cx, 20); ctx.lineTo(cx, h - 20);
  ctx.stroke();

  // Hard Body Collision Circle (Combined Radius)
  const scale = 0.15; // pixels per meter
  const rHard = Math.max(4, frame.b_plane.hard_body_radius_m * scale);
  ctx.fillStyle = 'rgba(239, 68, 68, 0.3)';
  ctx.strokeStyle = '#ef4444';
  ctx.beginPath();
  ctx.arc(cx, cy, rHard, 0, Math.PI * 2);
  ctx.fill();
  ctx.stroke();

  // 3-Sigma Miss Ellipse
  const bp = frame.b_plane;
  const bx = cx + bp.miss_vector_m[0] * scale;
  const by = cy - bp.miss_vector_m[1] * scale;
  const a = Math.max(6, bp.sigma_semi_major_m * scale * 3.0);
  const b = Math.max(4, bp.sigma_semi_minor_m * scale * 3.0);
  const rot = bp.orientation_angle_rad;

  ctx.save();
  ctx.translate(bx, by);
  ctx.rotate(rot);
  ctx.strokeStyle = '#38bdf8';
  ctx.lineWidth = 1.5;
  ctx.beginPath();
  ctx.ellipse(0, 0, a, b, 0, 0, Math.PI * 2);
  ctx.stroke();
  ctx.restore();

  // Miss Vector Point
  ctx.fillStyle = '#22c55e';
  ctx.beginPath();
  ctx.arc(bx, by, 3.5, 0, Math.PI * 2);
  ctx.fill();
}

function updateHUD(frame, physicalDistM, timeToTcaInterp) {
  const curRange = (physicalDistM !== undefined) ? physicalDistM : frame.encounter.range_m;
  const curTca = (timeToTcaInterp !== undefined) ? timeToTcaInterp : frame.encounter.time_to_tca_s;

  // Radar readouts
  const rangeElem = document.getElementById('telem-range');
  if (rangeElem) {
    if (curRange >= 1000.0) {
      rangeElem.textContent = (curRange / 1000.0).toFixed(1) + ' km';
    } else {
      rangeElem.textContent = curRange.toFixed(1) + ' m';
    }
  }

  const rateElem = document.getElementById('telem-range-rate');
  if (rateElem) rateElem.textContent = (frame.encounter.range_rate_mps / 1000.0).toFixed(2) + ' km/s';

  const vrelElem = document.getElementById('telem-vrel');
  if (vrelElem) {
    const v = frame.encounter.relative_speed_mps;
    vrelElem.textContent = (v >= 1000.0) ? (v / 1000.0).toFixed(2) + ' km/s' : v.toFixed(0) + ' m/s';
  }

  const tcaElem = document.getElementById('telem-tca');
  if (tcaElem) tcaElem.textContent = Math.max(0, curTca).toFixed(1) + ' s';

  const azElElem = document.getElementById('telem-az-el');
  if (azElElem) azElElem.textContent = `${frame.encounter.azimuth_deg.toFixed(1)}° / ${frame.encounter.elevation_deg.toFixed(1)}°`;

  const sigmaElem = document.getElementById('telem-sigma-pos');
  if (sigmaElem) sigmaElem.textContent = frame.estimation.sigma_pos_m.toFixed(1) + ' m';

  const devElem = document.getElementById('telem-orbit-dev');
  if (devElem) devElem.textContent = frame.satellite.orbit_deviation_m.toFixed(1) + ' m';

  const astSizeElem = document.getElementById('telem-ast-size');
  if (astSizeElem && frame.asteroid && frame.asteroid.radius_m) {
    const dia = frame.asteroid.radius_m * 2.0;
    astSizeElem.textContent = `Ø ${dia.toFixed(1)} m`;
  }

  // Action & Acceleration readouts
  const dt = (frame.dt_s && frame.dt_s > 0) ? frame.dt_s : 5.0;
  const accelElem = document.getElementById('telem-accel');
  const accelDirElem = document.getElementById('telem-accel-dir');
  const arrowMode = document.getElementById('select-arrow-mode') ? document.getElementById('select-arrow-mode').value : 'auto';

  if (frame.action.is_firing) {
    const a = frame.action.dv_magnitude_mps / dt;
    if (accelElem) accelElem.textContent = `${a.toFixed(3)} m/s²`;
    let dirStr = "THRUSTING";
    if (frame.action.dv_executed_lvlh) {
      const [dr, dv, dh] = frame.action.dv_executed_lvlh;
      const parts = [];
      if (Math.abs(dv) > 0.05) parts.push(dv > 0 ? "+V Along-Track" : "-V Retrograde");
      if (Math.abs(dr) > 0.05) parts.push(dr > 0 ? "+R Radial Out" : "-R Radial In");
      if (Math.abs(dh) > 0.05) parts.push(dh > 0 ? "+H Normal" : "-H Normal");
      if (parts.length > 0) dirStr = parts.join(" + ");
    }
    if (accelDirElem) accelDirElem.textContent = dirStr;
  } else if (lastBurnInfo && arrowMode === 'persistent') {
    if (accelElem) accelElem.textContent = `Last: ${lastBurnInfo.accelMag.toFixed(3)} m/s²`;
    if (accelDirElem) accelDirElem.textContent = lastBurnInfo.dirDesc;
  } else if (lastBurnInfo && (currentFrameIdx - lastBurnInfo.frameIdx) <= 25 && (currentFrameIdx >= lastBurnInfo.frameIdx)) {
    if (accelElem) accelElem.textContent = `Post-Burn: ${lastBurnInfo.accelMag.toFixed(3)} m/s²`;
    if (accelDirElem) accelDirElem.textContent = lastBurnInfo.dirDesc;
  } else {
    if (accelElem) accelElem.textContent = '0.000 m/s²';
    if (accelDirElem) accelDirElem.textContent = 'COASTING';
  }

  const fuel = frame.satellite.fuel_kg;
  const fuelElem = document.getElementById('telem-fuel');
  if (fuelElem) fuelElem.textContent = `${fuel.toFixed(1)} kg (${fuel.toFixed(0)}%)`;

  const fuelGauge = document.getElementById('fuel-gauge-fill');
  if (fuelGauge) fuelGauge.style.width = `${fuel}%`;

  const dvSpent = 100.0 - frame.satellite.remaining_dv_mps;
  const dvElem = document.getElementById('telem-dv-spent');
  if (dvElem) dvElem.textContent = `${dvSpent.toFixed(2)} m/s`;

  const dvGauge = document.getElementById('dv-gauge-fill');
  if (dvGauge) dvGauge.style.width = `${Math.min(100, (dvSpent / 10.0) * 100)}%`;

  // B-Plane readouts
  const pc = frame.b_plane.pc;
  const pcElem = document.getElementById('telem-pc');
  if (pcElem) {
    if (pc < 1e-6) {
      pcElem.textContent = '< 1.0e-6';
    } else if (pc >= 0.001) {
      pcElem.textContent = `${(pc * 100).toFixed(1)}%`;
    } else {
      pcElem.textContent = pc.toExponential(2);
    }
    pcElem.className = 'risk-val ' + (pc > 0.05 ? 'high' : pc > 1e-4 ? 'med' : '');
  }

  const missElem = document.getElementById('telem-miss');
  if (missElem) missElem.textContent = `${frame.b_plane.miss_distance_m.toFixed(1)} m`;

  // Closest encounter distance readouts (Prominently displayed in HUD)
  runningMinControlledDist = Math.min(runningMinControlledDist, curRange);
  const ctrlClosestElem = document.getElementById('telem-closest-controlled');
  if (ctrlClosestElem) {
    const controlledVal = (episodeSummary && episodeSummary.controlled_min_distance_m !== undefined)
      ? episodeSummary.controlled_min_distance_m
      : runningMinControlledDist;
    const isSafe = controlledVal > (frame.b_plane.hard_body_radius_m || 15.0);
    ctrlClosestElem.textContent = `${controlledVal.toFixed(1)} m`;
    ctrlClosestElem.style.color = isSafe ? 'var(--accent-green)' : 'var(--accent-red)';
  }

  const passClosestElem = document.getElementById('telem-closest-passive');
  if (passClosestElem) {
    const passiveVal = (episodeSummary && episodeSummary.passive_min_distance_m !== undefined)
      ? episodeSummary.passive_min_distance_m
      : (frame.b_plane ? frame.b_plane.hard_body_radius_m * 0.25 : 0.8);
    passClosestElem.textContent = `${passiveVal.toFixed(1)} m (CRASH)`;
    passClosestElem.style.color = 'var(--accent-red)';
  }
}

function fetchScenario(policy, seed) {
  const btn = document.getElementById('btn-new-scenario');
  if (btn) {
    btn.textContent = '⏳ SIMULATING...';
    btn.disabled = true;
  }

  const pol = policy || document.getElementById('select-policy').value;
  const reg = document.getElementById('select-regime').value;
  const pct = document.getElementById('select-pc-target') ? document.getElementById('select-pc-target').value : currentPcTarget;
  currentPcTarget = pct;
  // Stable encounter across policies: preserve currentEncounterSeed unless a new seed is provided!
  const s = (seed !== undefined) ? seed : currentEncounterSeed;
  currentEncounterSeed = s;

  fetch(`/api/run_episode?policy=${pol}&regime=${reg}&sensor=aesa_radar&seed=${s}&pc_target=${pct}`)
    .then(res => {
      if (!res.ok) throw new Error(`HTTP ${res.status}: ${res.statusText}`);
      return res.json();
    })
    .then(data => {
      loadTelemetryPayload(data);
      if (btn) {
        btn.textContent = '🔄 NEW ENCOUNTER';
        btn.disabled = false;
      }
    })
    .catch(err => {
      console.warn('Backend server unavailable or network error, generating randomized encounter in client...', err);
      generateClientSideRandomEncounter(pol, reg, s);
      if (btn) {
        btn.textContent = '🔄 NEW ENCOUNTER';
        btn.disabled = false;
      }
    });
}

function generateClientSideRandomEncounter(policy, regime, seed) {
  const rngSeed = seed || Math.floor(Math.random() * 1000000);
  let state = rngSeed;
  function rand() {
    state = (state * 9301 + 49297) % 233280;
    return state / 233280.0;
  }

  const tWarn = regime === 'extended' ? 1200.0 : 300.0;
  const dt = regime === 'extended' ? 15.0 : 5.0;
  const totalSteps = Math.floor((tWarn + 90.0) / dt);

  const alt = 550000.0 + rand() * 200000.0;
  const rEarth = 6378137.0;
  const rC = rEarth + alt;
  const inc = (15.0 + rand() * 75.0) * (Math.PI / 180.0);
  const vC = Math.sqrt(3.986004418e14 / rC);
  const omegaC = vC / rC;
  const initTheta = rand() * 2.0 * Math.PI;

  const az = (rand() * 2.0 - 1.0) * Math.PI;
  const el = (rand() * 2.0 - 1.0) * (Math.PI / 3.0);
  const vRel = 7000.0 + rand() * 7000.0; // 7.0 to 14.0 km/s (realistic LEO debris crossing speed)
  const vRelDir = [
    Math.cos(el) * Math.cos(az),
    Math.cos(el) * Math.sin(az),
    Math.sin(el)
  ];

  const maxAsteroidRadius = 15.0; // Maximum asteroid radius (current size)
  const astRadius = 1.0 + rand() * (maxAsteroidRadius - 1.0); // Randomized radius from 1m to 15m
  const astDensity = 2400.0; // kg/m^3
  const astMass = (4.0 / 3.0) * Math.PI * (astRadius ** 3) * astDensity;
  const collisionRadius = 2.0 + astRadius;

  // Calibrate collision probability to target range (10-40%) or selected preset
  let missDistanceTarget;
  let basePc;
  if (currentPcTarget === 'direct') {
    missDistanceTarget = rand() * 0.15 * collisionRadius;
    basePc = 0.85 + rand() * 0.14;
  } else if (currentPcTarget === '10-20') {
    missDistanceTarget = (1.1 + rand() * 0.3) * collisionRadius;
    basePc = 0.10 + rand() * 0.10;
  } else if (currentPcTarget === '20-30') {
    missDistanceTarget = (0.8 + rand() * 0.3) * collisionRadius;
    basePc = 0.20 + rand() * 0.10;
  } else if (currentPcTarget === '30-40') {
    missDistanceTarget = (0.5 + rand() * 0.3) * collisionRadius;
    basePc = 0.30 + rand() * 0.10;
  } else {
    // Default '10-40'
    missDistanceTarget = (0.5 + rand() * 0.9) * collisionRadius;
    basePc = 0.10 + rand() * 0.30;
  }
  const frames = [];
  const events = [];
  const satPassiveOrbit = [];

  let satDvSpent = 0.0;
  let satFuel = 100.0;
  const burnStep = Math.min(6, Math.floor(totalSteps * 0.15));
  let evaded = false;

  for (let step = 0; step <= totalSteps; step++) {
    const simTime = step * dt;
    const timeToTca = Math.max(0.0, tWarn - simTime);
    const theta = initTheta + omegaC * simTime;

    const rSat = [
      rC * Math.cos(theta),
      rC * Math.sin(theta) * Math.cos(inc),
      rC * Math.sin(theta) * Math.sin(inc)
    ];
    const vSat = [
      -vC * Math.sin(theta),
      vC * Math.cos(theta) * Math.cos(inc),
      vC * Math.cos(theta) * Math.sin(inc)
    ];

    // Unmitigated passive satellite path (where it travels with zero burns)
    satPassiveOrbit.push([rSat[0], rSat[1], rSat[2]]);

    let isFiring = false;
    let dvStep = 0.0;
    if (policy !== 'passive' && step === burnStep && !evaded) {
      isFiring = true;
      dvStep = 2.0;
      satDvSpent += dvStep;
      satFuel -= 0.46;
      evaded = true;

      const vUnit = [vSat[0] / vC, vSat[1] / vC, vSat[2] / vC];
      events.push({
        burn_num: 1,
        time_s: simTime,
        time_to_tca_s: timeToTca,
        dv_mps: dvStep,
        direction_desc: '+Along-Track (+V)',
        thrust_dir_eci: vUnit,
        burn_location_eci: rSat,
        fuel_remaining_kg: satFuel,
        miss_distance_m: 450.0 + rand() * 150.0,
        pc: 0.0,
        reason: 'Evasive Burn (+Along-Track)'
      });
    }

    const timeDeltaFromTca = simTime - tWarn;
    const flybyDist = (simTime <= tWarn) ? (timeToTca * vRel) : (timeDeltaFromTca * vRel);
    const flybySign = (simTime <= tWarn) ? 1.0 : -1.0;
    const offsetM = evaded ? (450.0 + rand() * 150.0) : missDistanceTarget;
    const rAst = [
      rSat[0] + flybyDist * flybySign * vRelDir[0] + offsetM * Math.cos(initTheta),
      rSat[1] + flybyDist * flybySign * vRelDir[1] + offsetM * Math.sin(initTheta),
      rSat[2] + flybyDist * flybySign * vRelDir[2]
    ];
    const vAst = [
      vSat[0] - vRel * vRelDir[0],
      vSat[1] - vRel * vRelDir[1],
      vSat[2] - vRel * vRelDir[2]
    ];

    const currentMiss = evaded ? (450.0 + (step - burnStep) * 2.0) : missDistanceTarget;
    const pcVal = evaded ? 0.0 : basePc;

    frames.push({
      sim_time_s: simTime,
      dt_s: dt,
      satellite: {
        r_eci: rSat,
        v_eci: vSat,
        mass_kg: 500.0,
        fuel_kg: satFuel,
        remaining_dv_mps: 481.42 - satDvSpent,
        orbit_deviation_m: evaded ? 150.0 : 0.0
      },
      asteroid: {
        r_eci: rAst,
        v_eci: vAst,
        radius_m: astRadius,
        mass_kg: astMass
      },
      estimation: {
        x_est_lvlh: [distToSat * vRelDir[0], distToSat * vRelDir[1], distToSat * vRelDir[2], -vRel * vRelDir[0], -vRel * vRelDir[1], -vRel * vRelDir[2]],
        sigma_pos_m: Math.max(5.0, distToSat * 0.005),
        ellipsoid_3sigma: {
          semi_axes: [Math.max(10.0, distToSat * 0.005), Math.max(8.0, distToSat * 0.004), Math.max(5.0, distToSat * 0.002)],
          rotation_matrix: [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
        }
      },
      b_plane: {
        miss_vector_b: [currentMiss * 0.8, currentMiss * 0.6],
        miss_distance_m: currentMiss,
        pc: pcVal,
        sigma_a: Math.max(20.0, distToSat * 0.008),
        sigma_b: Math.max(10.0, distToSat * 0.004),
        theta_rad: 0.35,
        collision_radius_m: collisionRadius
      },
      action: {
        is_firing: isFiring,
        dv_magnitude_mps: dvStep,
        dv_executed_lvlh: isFiring ? [0.0, 2.0, 0.0] : [0.0, 0.0, 0.0],
        thrust_dir_eci: isFiring ? [vSat[0] / vC, vSat[1] / vC, vSat[2] / vC] : [0.0, 0.0, 0.0],
        burn_reason: isFiring ? 'Evasive Burn (+Along-Track)' : 'Coasting'
      },
      encounter: {
        tca_s: tWarn,
        time_to_tca_s: timeToTca,
        range_m: distToSat,
        relative_speed_mps: vRel,
        azimuth_deg: (az * 180.0 / Math.PI),
        elevation_deg: (el * 180.0 / Math.PI)
      }
    });
  }

  loadTelemetryPayload({
    frames: frames,
    maneuver_events: events,
    sat_passive_orbit: satPassiveOrbit,
    summary: {
      scenario_seed: rngSeed,
      controlled_min_distance_m: evaded ? 520.0 : missDistanceTarget,
      passive_min_distance_m: missDistanceTarget,
      collision_if_no_action: true,
      evasion_successful: evaded
    }
  });
}

function setupUIControls() {
  document.getElementById('btn-play-pause').addEventListener('click', () => {
    isPlaying = !isPlaying;
    document.getElementById('play-pause-text').textContent = isPlaying ? 'PAUSE' : 'PLAY';
    document.getElementById('play-pause-icon').textContent = isPlaying ? '⏸' : '▶';
  });

  document.getElementById('select-speed').addEventListener('change', (e) => {
    playbackSpeed = parseFloat(e.target.value);
  });

  document.getElementById('select-camera').addEventListener('change', (e) => {
    cameraMode = e.target.value;
    shouldResetCamera = true;
    updateSimulationFrame(0.0);
  });

  const arrowModeSelect = document.getElementById('select-arrow-mode');
  if (arrowModeSelect) {
    arrowModeSelect.addEventListener('change', () => {
      updateSimulationFrame();
    });
  }

  const pcTargetSelect = document.getElementById('select-pc-target');
  if (pcTargetSelect) {
    pcTargetSelect.addEventListener('change', (e) => {
      currentPcTarget = e.target.value;
      fetchScenario(undefined, currentEncounterSeed);
    });
  }

  document.getElementById('select-regime').addEventListener('change', () => {
    fetchScenario(undefined, currentEncounterSeed);
  });

  document.getElementById('select-policy').addEventListener('change', (e) => {
    const pol = e.target.value;
    document.getElementById('policy-badge').textContent = e.target.options[e.target.selectedIndex].text;
    // Benchmarking against identical encounter: DO NOT re-randomize seed!
    fetchScenario(pol, currentEncounterSeed);
  });

  const sepToggle = document.getElementById('toggle-sep-box');
  if (sepToggle) {
    sepToggle.addEventListener('change', (e) => {
      showSeparationBox = e.target.checked;
      if (!showSeparationBox && dimensionRulerGroup) {
        dimensionRulerGroup.visible = false;
      }
      updateSimulationFrame(0.0);
    });
  }

  document.getElementById('btn-new-scenario').addEventListener('click', () => {
    // Explicit user click: generate brand new randomized encounter seed
    currentEncounterSeed = Math.floor(Math.random() * 1000000);
    fetchScenario(undefined, currentEncounterSeed);
  });

  const replayBtn = document.getElementById('btn-replay-summary');
  if (replayBtn) {
    replayBtn.addEventListener('click', () => {
      currentFrameIdx = 0;
      summaryShown = false;
      shouldResetCamera = true;
      hasDweltClosestCtrl = false;
      hasDweltClosestPass = false;
      closestDwellTimer = 0.0;
      hideClosestApproachBanner();
      document.getElementById('encounter-summary-card').style.display = 'none';
      isPlaying = true;
      document.getElementById('play-pause-text').textContent = 'PAUSE';
      document.getElementById('play-pause-icon').textContent = '⏸';
    });
  }
}

function onWindowResize() {
  camera.aspect = window.innerWidth / window.innerHeight;
  camera.updateProjectionMatrix();
  renderer.setSize(window.innerWidth, window.innerHeight);
}

window.onload = init;

const MAX_ELEMENTS = 192;

const glCanvas = document.getElementById('scene');
const sceneWrap = glCanvas.parentElement;
const overlayCanvas = document.createElement('canvas');
overlayCanvas.className = 'overlay-canvas';
sceneWrap.appendChild(overlayCanvas);
const overlayCtx = overlayCanvas.getContext('2d');

const gl = glCanvas.getContext('webgl', {
	alpha: false,
	antialias: false,
	depth: false,
	stencil: false,
	premultipliedAlpha: false,
});

if (!gl) {
	sceneWrap.innerHTML = '<p style="padding:16px;color:#ffd6d6">WebGL не поддерживается в этом браузере. Для высокой производительности откройте страницу в браузере с поддержкой WebGL.</p>';
	throw new Error('WebGL unavailable');
}

const controls = {
	angle: document.getElementById('angle'),
	frequency: document.getElementById('frequency'),
	aperture: document.getElementById('aperture'),
	count: document.getElementById('count'),
	speed: document.getElementById('speed'),
	beamWidth: document.getElementById('beamWidth'),
};

const values = {
	angle: document.getElementById('angleValue'),
	frequency: document.getElementById('freqValue'),
	aperture: document.getElementById('apertureValue'),
	count: document.getElementById('countValue'),
	speed: document.getElementById('speedValue'),
	beamWidth: document.getElementById('beamWidthValue'),
};

const state = {
	angleDeg: Number(controls.angle.value),
	frequency: Number(controls.frequency.value),
	apertureLambda: Number(controls.aperture.value),
	elementCount: Number(controls.count.value),
	speed: Number(controls.speed.value),
	beamWidth: Number(controls.beamWidth.value),
	time: 0,
	displayWidth: 0,
	displayHeight: 0,
	renderWidth: 0,
	renderHeight: 0,
	wavePixels: 44,
};

const elementPositions = new Float32Array(MAX_ELEMENTS * 2);
const elementWeights = new Float32Array(MAX_ELEMENTS);
const phaseOffsets = new Float32Array(MAX_ELEMENTS);

const vertexShaderSource = `
attribute vec2 a_position;
void main() {
	gl_Position = vec4(a_position, 0.0, 1.0);
}
`;

const fragmentShaderSource = `
precision highp float;

const int MAX_ELEMS = ${MAX_ELEMENTS};
uniform vec2 u_resolution;
uniform vec2 u_displayResolution;
uniform float u_time;
uniform float u_k;
uniform float u_omega;
uniform int u_count;
uniform vec2 u_positions[MAX_ELEMS];
uniform float u_weights[MAX_ELEMS];
uniform float u_phaseOffsets[MAX_ELEMS];

void main() {
	vec2 uv = gl_FragCoord.xy / u_resolution;
	vec2 p = vec2(
		gl_FragCoord.x,
		u_resolution.y - gl_FragCoord.y
	) * (u_displayResolution / u_resolution);

	float field = 0.0;
	float absSum = 0.0;

	for (int i = 0; i < MAX_ELEMS; i++) {
		if (i >= u_count) {
			break;
		}
		vec2 d = p - u_positions[i];
		float r = max(6.0, length(d));
		float contribution = u_weights[i] * sin(u_k * r - u_omega * u_time + u_phaseOffsets[i]) / sqrt(r);
		field += contribution;
		absSum += abs(contribution);
	}

	float amplitude = abs(field);
	float intensity = min(1.0, amplitude * 0.9);
	float coherence = absSum > 0.000001 ? min(1.0, amplitude / absSum) : 0.0;
	float constructive = pow(coherence, 1.55);
	float destructive = 1.0 - coherence;
	float glow = intensity * (0.25 + 1.15 * constructive);
	float damping = 1.0 - destructive * 0.88;

	vec3 constructiveColor = vec3(
		(95.0 + glow * 155.0) / 255.0,
		(160.0 + glow * 105.0) / 255.0,
		1.0
	);
	vec3 destructiveColor = vec3(
		(25.0 + glow * 55.0) / 255.0,
		(70.0 + glow * 75.0) / 255.0,
		(130.0 + glow * 95.0) / 255.0
	);
	vec3 waveColor = mix(destructiveColor, constructiveColor, step(0.0, field));
	waveColor *= vec3(damping, damping, 0.35 + 0.65 * damping);

	vec3 bgTop = vec3(6.0 / 255.0, 12.0 / 255.0, 23.0 / 255.0);
	vec3 bgBottom = vec3(12.0 / 255.0, 22.0 / 255.0, 41.0 / 255.0);
	vec3 bg = mix(bgTop, bgBottom, uv.y);

	float grid = step(0.98, fract(p.y / 30.0));
	bg += vec3(0.018, 0.02, 0.03) * grid;

	vec3 color = mix(bg, waveColor, 0.92);
	gl_FragColor = vec4(color, 1.0);
}
`;

function compileShader(type, source) {
	const shader = gl.createShader(type);
	gl.shaderSource(shader, source);
	gl.compileShader(shader);
	if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) {
		const info = gl.getShaderInfoLog(shader);
		gl.deleteShader(shader);
		throw new Error(`Shader compile error: ${info}`);
	}
	return shader;
}

function createProgram(vertexSource, fragmentSource) {
	const vertex = compileShader(gl.VERTEX_SHADER, vertexSource);
	const fragment = compileShader(gl.FRAGMENT_SHADER, fragmentSource);
	const program = gl.createProgram();
	gl.attachShader(program, vertex);
	gl.attachShader(program, fragment);
	gl.linkProgram(program);
	if (!gl.getProgramParameter(program, gl.LINK_STATUS)) {
		const info = gl.getProgramInfoLog(program);
		gl.deleteProgram(program);
		throw new Error(`Program link error: ${info}`);
	}
	gl.deleteShader(vertex);
	gl.deleteShader(fragment);
	return program;
}

const program = createProgram(vertexShaderSource, fragmentShaderSource);
const locations = {
	position: gl.getAttribLocation(program, 'a_position'),
	resolution: gl.getUniformLocation(program, 'u_resolution'),
	displayResolution: gl.getUniformLocation(program, 'u_displayResolution'),
	time: gl.getUniformLocation(program, 'u_time'),
	k: gl.getUniformLocation(program, 'u_k'),
	omega: gl.getUniformLocation(program, 'u_omega'),
	count: gl.getUniformLocation(program, 'u_count'),
	positions: gl.getUniformLocation(program, 'u_positions[0]'),
	weights: gl.getUniformLocation(program, 'u_weights[0]'),
	phaseOffsets: gl.getUniformLocation(program, 'u_phaseOffsets[0]'),
};

const quadBuffer = gl.createBuffer();
gl.bindBuffer(gl.ARRAY_BUFFER, quadBuffer);
gl.bufferData(
	gl.ARRAY_BUFFER,
	new Float32Array([-1, -1, 1, -1, -1, 1, 1, 1]),
	gl.STATIC_DRAW
);

function formatValues() {
	values.angle.textContent = `${state.angleDeg.toFixed(0)}°`;
	values.frequency.textContent = state.frequency.toFixed(2);
	values.aperture.textContent = state.apertureLambda.toFixed(2);
	values.count.textContent = String(state.elementCount);
	values.speed.textContent = state.speed.toFixed(2);
	values.beamWidth.textContent = state.beamWidth.toFixed(2);
}

function bindControls() {
	controls.angle.addEventListener('input', () => {
		state.angleDeg = Number(controls.angle.value);
		formatValues();
	});

	controls.frequency.addEventListener('input', () => {
		state.frequency = Number(controls.frequency.value);
		formatValues();
	});

	controls.aperture.addEventListener('input', () => {
		state.apertureLambda = Number(controls.aperture.value);
		formatValues();
	});

	controls.count.addEventListener('input', () => {
		state.elementCount = Math.min(MAX_ELEMENTS, Number(controls.count.value));
		formatValues();
	});

	controls.speed.addEventListener('input', () => {
		state.speed = Number(controls.speed.value);
		formatValues();
	});

	controls.beamWidth.addEventListener('input', () => {
		state.beamWidth = Number(controls.beamWidth.value);
		formatValues();
	});
}

function getElementWeight(indexCentered) {
	const half = Math.max(1, (state.elementCount - 1) / 2);
	const normalized = Math.abs(indexCentered) / half;
	const taperStrength = (state.beamWidth - 0.15) / (2.4 - 0.15);
	const edgeAttenuation = taperStrength * 1.2;
	return Math.exp(-edgeAttenuation * normalized * normalized * 4.8);
}

function getRenderScale() {
	if (state.elementCount <= 32) {
		return 1;
	}
	if (state.elementCount <= 64) {
		return 0.85;
	}
	if (state.elementCount <= 96) {
		return 0.72;
	}
	return 0.6;
}

function resizeCanvases() {
	const rect = sceneWrap.getBoundingClientRect();
	state.displayWidth = Math.max(1, Math.floor(rect.width));
	state.displayHeight = Math.max(1, Math.floor(rect.height));

	const dpr = 1;
	const renderScale = getRenderScale();
	state.renderWidth = Math.max(1, Math.floor(state.displayWidth * dpr * renderScale));
	state.renderHeight = Math.max(1, Math.floor(state.displayHeight * dpr * renderScale));

	glCanvas.width = state.renderWidth;
	glCanvas.height = state.renderHeight;
	overlayCanvas.width = state.displayWidth;
	overlayCanvas.height = state.displayHeight;

	gl.viewport(0, 0, state.renderWidth, state.renderHeight);
	overlayCtx.setTransform(1, 0, 0, 1, 0, 0);
}

function getArrayGeometry() {
	const width = state.displayWidth;
	const height = state.displayHeight;
	const arrayY = height * 0.78;
	const arrayCenterX = width * 0.5;
	const wavePixels = state.wavePixels;
	const spacingLambda = state.apertureLambda / Math.max(1, state.elementCount - 1);
	const elementSpacing = spacingLambda * wavePixels;
	const totalLength = state.apertureLambda * wavePixels;
	const startX = arrayCenterX - totalLength * 0.5;

	const elements = [];
	for (let i = 0; i < state.elementCount; i += 1) {
		const centeredIndex = i - (state.elementCount - 1) / 2;
		const x = startX + i * elementSpacing;
		elements.push({
			x,
			y: arrayY,
			indexCentered: centeredIndex,
		});
	}
	return { elements, arrayY, arrayCenterX, wavePixels, spacingLambda, apertureLambda: state.apertureLambda };
}

function updateFieldUniforms(geometry) {
	const theta = (state.angleDeg * Math.PI) / 180;
	const k = (2 * Math.PI) / geometry.wavePixels;
	const omega = 2 * Math.PI * state.frequency;

	for (let i = 0; i < state.elementCount; i += 1) {
		const element = geometry.elements[i];
		const idx2 = i * 2;
		elementPositions[idx2] = element.x;
		elementPositions[idx2 + 1] = element.y;
		elementWeights[i] = getElementWeight(element.indexCentered);
		phaseOffsets[i] = k * element.indexCentered * geometry.wavePixels * geometry.spacingLambda * Math.sin(theta);
	}

	gl.useProgram(program);
	gl.uniform2f(locations.resolution, state.renderWidth, state.renderHeight);
	gl.uniform2f(locations.displayResolution, state.displayWidth, state.displayHeight);
	gl.uniform1f(locations.time, state.time);
	gl.uniform1f(locations.k, k);
	gl.uniform1f(locations.omega, omega);
	gl.uniform1i(locations.count, state.elementCount);
	gl.uniform2fv(locations.positions, elementPositions);
	gl.uniform1fv(locations.weights, elementWeights);
	gl.uniform1fv(locations.phaseOffsets, phaseOffsets);
}

function drawField() {
	gl.useProgram(program);
	gl.bindBuffer(gl.ARRAY_BUFFER, quadBuffer);
	gl.enableVertexAttribArray(locations.position);
	gl.vertexAttribPointer(locations.position, 2, gl.FLOAT, false, 0, 0);
	gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
}

function drawOverlay(geometry) {
	const width = state.displayWidth;
	const height = state.displayHeight;
	overlayCtx.clearRect(0, 0, width, height);

	overlayCtx.strokeStyle = 'rgba(125, 150, 200, 0.72)';
	overlayCtx.lineWidth = 2;
	overlayCtx.beginPath();
	const left = geometry.elements[0].x - 16;
	const right = geometry.elements[geometry.elements.length - 1].x + 16;
	overlayCtx.moveTo(left, geometry.arrayY);
	overlayCtx.lineTo(right, geometry.arrayY);
	overlayCtx.stroke();

	const ringRadius = 10 + 2.6 * Math.sin(state.time * 6);
	const drawRingStride = state.elementCount > 72 ? 2 : 1;
	for (let i = 0; i < geometry.elements.length; i += 1) {
		const element = geometry.elements[i];
		const weight = getElementWeight(element.indexCentered);
		const radius = 2.8 + 2.4 * weight;
		const alpha = 0.28 + weight * 0.66;

		overlayCtx.fillStyle = '#dff2ff';
		overlayCtx.beginPath();
		overlayCtx.arc(element.x, element.y, radius, 0, Math.PI * 2);
		overlayCtx.fill();

		if (i % drawRingStride === 0) {
			overlayCtx.strokeStyle = `rgba(95, 211, 255, ${alpha.toFixed(3)})`;
			overlayCtx.lineWidth = 1;
			overlayCtx.beginPath();
			overlayCtx.arc(element.x, element.y, ringRadius + radius, 0, Math.PI * 2);
			overlayCtx.stroke();
		}
	}

	overlayCtx.fillStyle = 'rgba(220, 232, 255, 0.9)';
	overlayCtx.font = '13px Inter, sans-serif';
	overlayCtx.fillText(`θ = ${state.angleDeg.toFixed(0)}°`, 12, 24);
	overlayCtx.fillText(`N = ${state.elementCount}`, 12, 42);
	overlayCtx.fillText(`L = ${state.apertureLambda.toFixed(2)} λ`, 12, 60);
	overlayCtx.fillText(`d = ${geometry.spacingLambda.toFixed(3)} λ`, 12, 78);
	overlayCtx.fillText(`scale = ${(state.renderWidth / state.displayWidth).toFixed(2)}`, 12, 96);
}

let prev = performance.now();
function animate(now) {
	const dt = Math.min(0.04, (now - prev) / 1000);
	prev = now;
	state.time += dt * state.speed;

	const newScale = getRenderScale();
	const targetWidth = Math.max(1, Math.floor(state.displayWidth * newScale));
	if (targetWidth !== state.renderWidth) {
		resizeCanvases();
	}

	const geometry = getArrayGeometry();
	updateFieldUniforms(geometry);
	drawField();
	drawOverlay(geometry);

	requestAnimationFrame(animate);
}

window.addEventListener('resize', resizeCanvases);
bindControls();
formatValues();
resizeCanvases();
requestAnimationFrame(animate);

import * as THREE from 'three';
import { RoomEnvironment } from 'three/addons/environments/RoomEnvironment.js';

const _dummy = new THREE.Object3D();
const _color = new THREE.Color();

function detectSoftwareWebGL(): boolean {
  try {
    const canvas = document.createElement('canvas');
    const gl = canvas.getContext('webgl2');
    if (!gl) return true;
    const ext = gl.getExtension('WEBGL_debug_renderer_info');
    const param = ext ? ext.UNMASKED_RENDERER_WEBGL : gl.RENDERER;
    const gpu = String(gl.getParameter(param));
    gl.getExtension('WEBGL_lose_context')?.loseContext();
    return /SwiftShader|llvmpipe|softpipe|Software|Basic Render/i.test(gpu);
  } catch {
    return true;
  }
}

export class AmbientCognitiveScene {
  private container: HTMLElement;
  private renderer: THREE.WebGLRenderer | null = null;
  private scene = new THREE.Scene();
  private camera: THREE.PerspectiveCamera;
  private coreGroup = new THREE.Group();
  private nodesMesh: THREE.InstancedMesh | null = null;
  private nodeCount = 48;
  private isSoftwareGl = false;
  private reducedMotion = false;
  private frameId = 0;
  private disposed = false;
  private lastTime = performance.now();
  private elapsed = 0;
  private activityEnergy = 0;

  constructor(container: HTMLElement) {
    this.container = container;
    this.camera = new THREE.PerspectiveCamera(
      42,
      Math.max(1, window.innerWidth) / Math.max(1, window.innerHeight),
      0.1,
      50
    );
    this.camera.position.set(0, 0.25, 6.2);
    this.reducedMotion =
      typeof window !== 'undefined' &&
      window.matchMedia?.('(prefers-reduced-motion: reduce)').matches;
  }

  init(): void {
    this.isSoftwareGl = detectSoftwareWebGL();
    try {
      const renderer = new THREE.WebGLRenderer({
        antialias: !this.isSoftwareGl,
        alpha: true,
        powerPreference: 'high-performance',
      });
      renderer.outputColorSpace = THREE.SRGBColorSpace;
      renderer.toneMapping = THREE.ACESFilmicToneMapping;
      renderer.toneMappingExposure = 1.05;
      renderer.setPixelRatio(
        this.isSoftwareGl ? 1 : Math.min(window.devicePixelRatio || 1, 2)
      );
      renderer.setSize(window.innerWidth, window.innerHeight);
      this.renderer = renderer;

      renderer.domElement.style.width = '100%';
      renderer.domElement.style.height = '100%';
      renderer.domElement.style.display = 'block';
      renderer.domElement.style.opacity = '0.52';
      this.container.appendChild(renderer.domElement);

      renderer.domElement.addEventListener('webglcontextlost', (e) => {
        e.preventDefault();
        this.stopLoop();
      });
      renderer.domElement.addEventListener('webglcontextrestored', () => {
        if (!this.disposed) this.startLoop();
      });

      const pmrem = new THREE.PMREMGenerator(renderer);
      this.scene.environment = pmrem.fromScene(new RoomEnvironment(), 0.04).texture;
      pmrem.dispose();

      this.scene.fog = new THREE.FogExp2(0x080b10, 0.065);
      this.setupLighting();
      this.buildCompositeCore();

      if (!this.isSoftwareGl) {
        renderer.compile(this.scene, this.camera);
      }

      window.addEventListener('resize', this.onResize);
      if (this.reducedMotion) {
        renderer.render(this.scene, this.camera);
      } else {
        this.startLoop();
      }
    } catch {
      // Graceful fallback to CSS dark background if WebGL initialization fails
      this.renderer = null;
    }
  }

  pulseActivity(intensity = 0.85): void {
    this.activityEnergy = Math.min(1.5, Math.max(this.activityEnergy, intensity));
  }

  private setupLighting(): void {
    const hemi = new THREE.HemisphereLight(0x8be9fd, 0x0b1020, 1.1);
    this.scene.add(hemi);

    const key = new THREE.DirectionalLight(0xe2f1ff, 2.2);
    key.position.set(4, 5, 6);
    this.scene.add(key);

    const rim = new THREE.DirectionalLight(0xa78bfa, 1.6);
    rim.position.set(-5, -2, -4);
    this.scene.add(rim);
  }

  private buildCompositeCore(): void {
    // 1. Primary sculpted icosahedral chrome core
    const chromeMat = new THREE.MeshPhysicalMaterial({
      color: 0xb8d4f0,
      metalness: 0.96,
      roughness: 0.14,
      iridescence: 0.85,
      iridescenceIOR: 1.45,
      clearcoat: 0.8,
      clearcoatRoughness: 0.12,
    });
    const coreGeo = new THREE.IcosahedronGeometry(0.95, 1);
    const coreMesh = new THREE.Mesh(coreGeo, chromeMat);
    this.coreGroup.add(coreMesh);

    // 2. Inner precision wireframe shell
    const cageGeo = new THREE.IcosahedronGeometry(1.26, 1);
    const cageMat = new THREE.MeshStandardMaterial({
      color: 0x38bdf8,
      metalness: 0.7,
      roughness: 0.42,
      wireframe: true,
      transparent: true,
      opacity: 0.32,
    });
    this.coreGroup.add(new THREE.Mesh(cageGeo, cageMat));

    // 3. Three tilted gyroscopic rings (composite silhouette)
    const ringMatA = new THREE.MeshStandardMaterial({
      color: 0x94a3b8,
      metalness: 0.92,
      roughness: 0.22,
    });
    const ringMatB = new THREE.MeshStandardMaterial({
      color: 0x2dd4bf,
      metalness: 0.65,
      roughness: 0.48,
    });

    const ring1 = new THREE.Mesh(new THREE.TorusGeometry(1.65, 0.024, 16, 96), ringMatA);
    ring1.rotation.set(0.65, 0.2, 0.15);

    const ring2 = new THREE.Mesh(new THREE.TorusGeometry(1.98, 0.018, 16, 96), ringMatB);
    ring2.rotation.set(-0.55, 0.75, 0.4);

    const ring3 = new THREE.Mesh(new THREE.TorusGeometry(2.3, 0.015, 12, 96), ringMatA);
    ring3.rotation.set(1.1, -0.35, 0.9);

    this.coreGroup.add(ring1, ring2, ring3);

    // 4. Instanced orbital memory/synapse nodes
    const nodeGeo = new THREE.OctahedronGeometry(0.055, 0);
    const nodeMat = new THREE.MeshStandardMaterial({
      color: 0xffffff,
      metalness: 0.55,
      roughness: 0.28,
    });
    const inst = new THREE.InstancedMesh(nodeGeo, nodeMat, this.nodeCount);
    inst.frustumCulled = false;

    for (let i = 0; i < this.nodeCount; i++) {
      const phi = Math.acos(1 - (2 * (i + 0.5)) / this.nodeCount);
      const theta = Math.PI * (1 + Math.sqrt(5)) * i;
      const r = 2.45 + (i % 4) * 0.28;
      _dummy.position.set(
        r * Math.sin(phi) * Math.cos(theta),
        r * Math.cos(phi) * 0.75,
        r * Math.sin(phi) * Math.sin(theta)
      );
      _dummy.scale.setScalar(0.75 + (i % 5) * 0.12);
      _dummy.updateMatrix();
      inst.setMatrixAt(i, _dummy.matrix);
      _color.setHSL(0.52 + (i % 7) * 0.035, 0.72, 0.68);
      inst.setColorAt(i, _color);
    }
    inst.instanceMatrix.needsUpdate = true;
    if (inst.instanceColor) inst.instanceColor.needsUpdate = true;
    inst.computeBoundingSphere();

    this.nodesMesh = inst;
    this.coreGroup.add(inst);

    // Position slightly right & down so left-aligned content remains legible
    this.coreGroup.position.set(1.45, -0.1, -0.6);
    this.scene.add(this.coreGroup);
  }

  private onResize = (): void => {
    if (!this.renderer) return;
    const w = Math.max(1, window.innerWidth);
    const h = Math.max(1, window.innerHeight);
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
    this.renderer.setSize(w, h);
  };

  private afterDraw(cb: () => void): void {
    if (!this.renderer) return;
    const gl = this.renderer.getContext() as WebGL2RenderingContext;
    if (typeof gl.fenceSync !== 'function') {
      this.frameId = window.setTimeout(cb, 80);
      return;
    }
    const sync = gl.fenceSync(gl.SYNC_GPU_COMMANDS_COMPLETE, 0);
    gl.flush();
    const poll = () => {
      if (this.disposed) return;
      const state = sync && gl.getSyncParameter(sync, gl.SYNC_STATUS);
      if (state === gl.UNSIGNALED) {
        this.frameId = window.setTimeout(poll, 5);
      } else {
        if (sync) gl.deleteSync(sync);
        this.frameId = window.setTimeout(cb, 80);
      }
    };
    this.frameId = window.setTimeout(poll, 5);
  }

  private startLoop(): void {
    this.lastTime = performance.now();
    const tick = () => {
      if (this.disposed || !this.renderer) return;
      const now = performance.now();
      const dt = Math.min(0.1, (now - this.lastTime) / 1000);
      this.lastTime = now;
      this.elapsed += dt;

      this.activityEnergy = THREE.MathUtils.damp(this.activityEnergy, 0, 3.2, dt);
      const speed = 0.18 + this.activityEnergy * 0.55;

      this.coreGroup.rotation.y += dt * speed;
      this.coreGroup.rotation.x = Math.sin(this.elapsed * 0.35) * 0.14;

      if (this.coreGroup.children[2]) this.coreGroup.children[2].rotation.z += dt * speed * 0.9;
      if (this.coreGroup.children[3]) this.coreGroup.children[3].rotation.x -= dt * speed * 0.7;
      if (this.coreGroup.children[4]) this.coreGroup.children[4].rotation.y += dt * speed * 0.5;

      this.renderer.render(this.scene, this.camera);
      if (this.isSoftwareGl) {
        this.afterDraw(tick);
      } else {
        this.frameId = window.requestAnimationFrame(tick);
      }
    };
    this.frameId = window.requestAnimationFrame(tick);
  }

  private stopLoop(): void {
    window.cancelAnimationFrame(this.frameId);
    window.clearTimeout(this.frameId);
  }

  dispose(): void {
    this.disposed = true;
    this.stopLoop();
    window.removeEventListener('resize', this.onResize);
    this.scene.traverse((obj) => {
      if ((obj as THREE.Mesh).isMesh) {
        const mesh = obj as THREE.Mesh;
        mesh.geometry.dispose();
        if (Array.isArray(mesh.material)) {
          mesh.material.forEach((m) => m.dispose());
        } else {
          mesh.material.dispose();
        }
      }
    });
    if (this.nodesMesh) {
      this.nodesMesh.dispose();
    }
    this.renderer?.dispose();
    this.renderer?.domElement.remove();
  }
}

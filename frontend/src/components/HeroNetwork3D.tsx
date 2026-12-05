"use client";

import { useMemo, useRef } from "react";
import { Canvas, useFrame } from "@react-three/fiber";
import { Float, Line, Sparkles } from "@react-three/drei";
import * as THREE from "three";

interface GraphNode3D {
  pos: [number, number, number];
  color: string;
  size: number;
}

const NODE_PALETTE = ["#22D3EE", "#8B5CF6", "#34D399", "#818CF8", "#FBBF24", "#38BDF8"];

function KnowledgeCluster() {
  const groupRef = useRef<THREE.Group>(null);

  const { nodes, edges } = useMemo(() => {
    const pts: GraphNode3D[] = [];
    const count = 22;
    for (let i = 0; i < count; i++) {
      const phi = Math.acos(1 - (2 * (i + 0.5)) / count);
      const theta = Math.PI * (1 + Math.sqrt(5)) * i;
      const radius = 2.0 + (i % 3) * 0.45;
      pts.push({
        pos: [
          radius * Math.sin(phi) * Math.cos(theta),
          radius * Math.sin(phi) * Math.sin(theta),
          radius * Math.cos(phi),
        ],
        color: NODE_PALETTE[i % NODE_PALETTE.length],
        size: i % 5 === 0 ? 0.14 : 0.085,
      });
    }

    const edgePairs: Array<[[number, number, number], [number, number, number]]> = [];
    for (let i = 0; i < pts.length; i++) {
      for (let j = i + 1; j < pts.length; j++) {
        const dx = pts[i].pos[0] - pts[j].pos[0];
        const dy = pts[i].pos[1] - pts[j].pos[1];
        const dz = pts[i].pos[2] - pts[j].pos[2];
        const dist = Math.sqrt(dx * dx + dy * dy + dz * dz);
        if (dist < 2.25) {
          edgePairs.push([pts[i].pos, pts[j].pos]);
        }
      }
    }
    return { nodes: pts, edges: edgePairs };
  }, []);

  useFrame((state, delta) => {
    if (!groupRef.current) return;
    groupRef.current.rotation.y += delta * 0.14;
    groupRef.current.rotation.x = Math.sin(state.clock.elapsedTime * 0.25) * 0.12;
  });

  return (
    <group ref={groupRef}>
      <Float speed={1.5} rotationIntensity={0.2} floatIntensity={0.35}>
        {/* Central core paper sphere */}
        <mesh>
          <icosahedronGeometry args={[0.42, 1]} />
          <meshStandardMaterial
            color="#22D3EE"
            emissive="#0891B2"
            emissiveIntensity={0.9}
            wireframe
          />
        </mesh>

        {edges.map((pair, idx) => (
          <Line
            key={idx}
            points={pair}
            color={idx % 2 === 0 ? "#22D3EE" : "#8B5CF6"}
            opacity={0.28}
            transparent
            lineWidth={1}
          />
        ))}

        {nodes.map((node, idx) => (
          <mesh key={idx} position={node.pos}>
            <sphereGeometry args={[node.size, 18, 18]} />
            <meshStandardMaterial
              color={node.color}
              emissive={node.color}
              emissiveIntensity={0.65}
              roughness={0.25}
              metalness={0.3}
            />
          </mesh>
        ))}
      </Float>
      <Sparkles count={65} scale={6.5} size={1.6} speed={0.25} color="#38BDF8" opacity={0.45} />
    </group>
  );
}

export function HeroNetwork3D() {
  return (
    <div className="relative h-[360px] sm:h-[430px] w-full rounded-2xl border border-cyan-400/20 bg-navy-950/60 overflow-hidden shadow-glow-cyan">
      <div className="pointer-events-none absolute inset-0 bg-gradient-to-tr from-cyan-500/10 via-transparent to-violet-500/15" />
      <Canvas camera={{ position: [0, 0, 6.2], fov: 46 }} dpr={[1, 1.5]}>
        <ambientLight intensity={0.65} />
        <pointLight position={[5, 5, 5]} intensity={1.8} color="#22D3EE" />
        <pointLight position={[-5, -4, -3]} intensity={1.4} color="#8B5CF6" />
        <KnowledgeCluster />
      </Canvas>
      <div className="pointer-events-none absolute bottom-3 left-3 right-3 flex items-center justify-between rounded-xl border border-slate-800/80 bg-midnight/80 px-3.5 py-2 backdrop-blur-md text-xs text-slate-300">
        <span className="flex items-center gap-2">
          <span className="h-2 w-2 rounded-full bg-cyan-400 animate-pulse" />
          Live 3D Scientific Knowledge Network
        </span>
        <span className="font-mono text-[11px] text-cyan-300">SciBERT + T5-Small</span>
      </div>
    </div>
  );
}

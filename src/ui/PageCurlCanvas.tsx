import React, { useMemo } from 'react';
import {
  Canvas,
  Vertices,
  ImageShader,
  SkImage,
} from '@shopify/react-native-skia';

interface PageCurlCanvasProps {
  image: SkImage;
  width: number;
  height: number;
  progress: number; // 0 = flat, 1 = fully turned
  curlRadius?: number;
  cols?: number;
  rows?: number;
}

/**
 * Curl displacement along the curl direction.
 * Adapted from deebov/pagecurl's curlDisplace() (geometry/mesh.ts).
 *
 * The page wraps around a cylinder of radius r. The fold line is at distance `fold`
 * along the curl direction. Points before the fold stay flat; points past it wrap
 * around the cylinder; points past the half-circumference reflect to the back.
 *
 * @param d Distance of the point from the origin, along the curl direction
 * @param fold Position of the fold line along the curl direction
 * @param r Cylinder radius
 * @returns [displacement, sinTheta] — displacement to add to d, and sin of the arc angle
 */
function curlDisplace(d: number, fold: number, r: number): [number, number] {
  const HALF_PI = Math.PI / 2;
  const diff = fold - d;
  const theta = diff / r + HALF_PI;

  if (theta < 0) {
    return [0, 0]; // Before the fold — flat
  }

  if (theta < Math.PI) {
    // On the cylinder surface: arc length displacement
    const sin = Math.sin(theta);
    return [(theta - sin) * r, sin];
  }

  // Past half-cylinder — reflected to the back side.
  // Matches deebov/pagecurl: displacement = 2 * diff (continuous at θ=π where both give π*r).
  return [2 * diff, 0];
}

/**
 * Renders an image with a page-curl deformation using Skia mesh rendering.
 *
 * Techniques adapted from deebov/pagecurl (github.com/deebov/pagecurl):
 * - curlDisplace() cylinder mapping from geometry/mesh.ts
 * - Radius as fraction of page width (RADIUS_MID = 0.15)
 * - Shading overlay near the fold for depth
 */
export function PageCurlCanvas({
  image,
  width,
  height,
  progress,
  curlRadius,
  cols = 48,
  rows = 48,
}: PageCurlCanvasProps) {
  const radius = curlRadius ?? width * 0.15;

  // Curl direction: mostly horizontal (right to left), slight downward tilt
  const angle = 0.12; // radians of downward tilt
  const cosA = Math.cos(angle);
  const sinA = Math.sin(angle);

  // Maximum distance along curl direction (bottom-left corner)
  const dMax = width * cosA + height * sinA;

  // Fold line: starts before the page (nothing curled) and sweeps past it (fully curled).
  // At progress=0: fold = -r*π/2 → all points have theta < 0 → flat
  // At progress=1: fold = dMax + r*π/2 → all points past half-cylinder → reflected
  const fold = -radius * Math.PI / 2 + progress * (dMax + radius * Math.PI);

  const imgW = image.width();
  const imgH = image.height();

  // Build the deformed mesh
  const { positions, texCoords, indices } = useMemo(() => {
    const positions: { x: number; y: number }[] = [];
    const texCoords: { x: number; y: number }[] = [];
    const indices: number[] = [];

    for (let r = 0; r <= rows; r++) {
      for (let c = 0; c <= cols; c++) {
        const ox = (c / cols) * width;
        const oy = (r / rows) * height;

        // Decompose into curl-direction (d) and perpendicular (perp) components.
        // curlDir = (-cosA, sinA), perpDir = (sinA, cosA), origin at (width, 0).
        const d = (width - ox) * cosA + oy * sinA;
        const perp = (ox - width) * sinA + oy * cosA;

        const [disp] = curlDisplace(d, fold, radius);

        // Displace only the curl-direction component, then reconstruct 2D position.
        const dd = d + disp;
        const fx = width - dd * cosA + perp * sinA;

        // Cylinder lift: as the page wraps, it rises in Z (simulated as -Y offset)
        const lift = disp > 0 ? radius * (1 - Math.cos(Math.min(disp / radius, Math.PI))) : 0;
        const fy = dd * sinA + perp * cosA - lift * 0.3;

        positions.push({ x: fx, y: fy });
        texCoords.push({
          x: (c / cols) * imgW,
          y: (r / rows) * imgH,
        });
      }
    }

    for (let r = 0; r < rows; r++) {
      for (let c = 0; c < cols; c++) {
        const tl = r * (cols + 1) + c;
        const tr = tl + 1;
        const bl = tl + (cols + 1);
        const br = bl + 1;
        indices.push(tl, tr, bl, tr, br, bl);
      }
    }

    return { positions, texCoords, indices };
  }, [progress, width, height, radius, cols, rows, fold, cosA, sinA, imgW, imgH]);
  return (
    <Canvas style={{ width, height }}>
      {/* Main page with curl deformation */}
      <Vertices
        mode="triangles"
        vertices={positions}
        textures={texCoords}
        indices={indices}
        blendMode="srcOver"
      >
        <ImageShader image={image} />
      </Vertices>
    </Canvas>
  );
}

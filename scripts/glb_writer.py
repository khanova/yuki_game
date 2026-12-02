"""
Clean, spec-compliant glTF 2.0 binary (.glb) writer with full support for:
- Multi-primitive meshes (body, eyes, whiskers, translucent fins, etc.)
- Embedded PNG textures (baseColorTexture)
- Skeletal rigging (nodes hierarchy, skins, inverseBindMatrices, JOINTS_0, WEIGHTS_0)
- Exact 4-byte buffer alignment and accurate accessor min/max bounds
"""

import io
import json
import struct
import numpy as np
from PIL import Image


def _pad4(data: bytes, pad_byte: bytes = b"\x00") -> bytes:
    rem = len(data) % 4
    if rem:
        return data + pad_byte * (4 - rem)
    return data


def _compute_world_matrices(bones):
    """Compute world transform matrices for a list of Bone dicts with parent index and translation."""
    world = []
    for i, b in enumerate(bones):
        t = np.eye(4, dtype=np.float32)
        pos = b["translation"]
        t[0, 3], t[1, 3], t[2, 3] = pos[0], pos[1], pos[2]
        parent = b.get("parent", -1)
        if parent >= 0:
            w = world[parent] @ t
        else:
            w = t
        world.append(w)
    return world


class GLBBuilder:
    def __init__(self):
        self.bin_chunks = []
        self.bin_len = 0
        self.buffer_views = []
        self.accessors = []
        self.images = []
        self.textures = []
        self.samplers = [
            {
                "magFilter": 9729,  # LINEAR
                "minFilter": 9987,  # LINEAR_MIPMAP_LINEAR
                "wrapS": 10497,     # REPEAT
                "wrapT": 10497,     # REPEAT
            }
        ]
        self.materials = []
        self.meshes = []
        self.nodes = []
        self.skins = []

    def _append_bytes(self, raw: bytes, target=None) -> int:
        # Align offset to 4 bytes
        pad = (4 - (self.bin_len % 4)) % 4
        if pad:
            self.bin_chunks.append(b"\x00" * pad)
            self.bin_len += pad
        offset = self.bin_len
        self.bin_chunks.append(raw)
        self.bin_len += len(raw)
        bv = {
            "buffer": 0,
            "byteOffset": offset,
            "byteLength": len(raw),
        }
        if target is not None:
            bv["target"] = target
        idx = len(self.buffer_views)
        self.buffer_views.append(bv)
        return idx

    def _add_accessor(self, arr: np.ndarray, comp_type: int, acc_type: str, target=None, include_minmax=False) -> int:
        arr = np.ascontiguousarray(arr)
        bv_idx = self._append_bytes(arr.tobytes(), target=target)
        acc = {
            "bufferView": bv_idx,
            "componentType": comp_type,
            "count": int(arr.shape[0]),
            "type": acc_type,
        }
        if include_minmax and arr.shape[0] > 0:
            if arr.ndim == 1:
                acc["min"] = [float(np.min(arr))]
                acc["max"] = [float(np.max(arr))]
            else:
                acc["min"] = [float(x) for x in np.min(arr, axis=0)]
                acc["max"] = [float(x) for x in np.max(arr, axis=0)]
        idx = len(self.accessors)
        self.accessors.append(acc)
        return idx

    def add_texture_pil(self, img: Image.Image) -> int:
        buf = io.BytesIO()
        img.save(buf, format="PNG", optimize=True)
        png_bytes = buf.getvalue()
        bv_idx = self._append_bytes(png_bytes)
        img_idx = len(self.images)
        self.images.append({
            "bufferView": bv_idx,
            "mimeType": "image/png",
        })
        tex_idx = len(self.textures)
        self.textures.append({
            "sampler": 0,
            "source": img_idx,
        })
        return tex_idx

    def add_material(
        self,
        name: str,
        base_color=(1.0, 1.0, 1.0, 1.0),
        texture_idx=None,
        roughness=0.75,
        metallic=0.0,
        emissive=(0.0, 0.0, 0.0),
        double_sided=False,
        alpha_mode="OPAQUE",
    ) -> int:
        pbr = {
            "baseColorFactor": [float(c) for c in base_color],
            "roughnessFactor": float(roughness),
            "metallicFactor": float(metallic),
        }
        if texture_idx is not None:
            pbr["baseColorTexture"] = {"index": int(texture_idx)}
        mat = {
            "name": name,
            "pbrMetallicRoughness": pbr,
            "doubleSided": bool(double_sided),
        }
        if any(e > 0.0 for e in emissive):
            mat["emissiveFactor"] = [float(e) for e in emissive]
        if alpha_mode != "OPAQUE":
            mat["alphaMode"] = alpha_mode
        idx = len(self.materials)
        self.materials.append(mat)
        return idx

    def build_model(self, name: str, primitives: list, bones: list | None = None) -> bytes:
        """
        primitives: list of dicts:
          - positions: (N, 3) float32
          - normals: (N, 3) float32
          - uvs: (N, 2) float32
          - indices: (M,) uint32
          - material: int
          - joints: optional (N, 4) uint16
          - weights: optional (N, 4) float32
        bones: optional list of dicts:
          - name: str
          - parent: int (-1 for root bone)
          - translation: (x, y, z) LOCAL translation relative to parent
        """
        gltf_prims = []
        has_skin = bones is not None and len(bones) > 0

        for p in primitives:
            pos = np.asarray(p["positions"], dtype=np.float32)
            nrm = np.asarray(p["normals"], dtype=np.float32)
            uv = np.asarray(p["uvs"], dtype=np.float32)
            idx = np.asarray(p["indices"], dtype=np.uint32).reshape(-1)

            # Sanitize NaN/Inf just in case
            pos = np.nan_to_num(pos, nan=0.0, posinf=0.0, neginf=0.0)
            nrm_len = np.linalg.norm(nrm, axis=1, keepdims=True)
            nrm = np.where(nrm_len > 1e-7, nrm / np.maximum(nrm_len, 1e-7), np.array([0.0, 1.0, 0.0], dtype=np.float32))

            pos_acc = self._add_accessor(pos, 5126, "VEC3", target=34962, include_minmax=True)
            nrm_acc = self._add_accessor(nrm, 5126, "VEC3", target=34962)
            uv_acc = self._add_accessor(uv, 5126, "VEC2", target=34962)
            idx_acc = self._add_accessor(idx, 5125, "SCALAR", target=34963)

            attrs = {
                "POSITION": pos_acc,
                "NORMAL": nrm_acc,
                "TEXCOORD_0": uv_acc,
            }

            if has_skin:
                joints = np.asarray(p["joints"], dtype=np.uint16)
                weights = np.asarray(p["weights"], dtype=np.float32)
                # Normalize weights
                wsum = np.sum(weights, axis=1, keepdims=True)
                weights = np.where(wsum > 1e-6, weights / np.maximum(wsum, 1e-6), np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32))
                attrs["JOINTS_0"] = self._add_accessor(joints, 5123, "VEC4", target=34962)
                attrs["WEIGHTS_0"] = self._add_accessor(weights, 5126, "VEC4", target=34962)

            gltf_prims.append({
                "attributes": attrs,
                "indices": idx_acc,
                "material": int(p["material"]),
                "mode": 4,  # TRIANGLES
            })

        mesh_idx = len(self.meshes)
        self.meshes.append({"name": name, "primitives": gltf_prims})

        scene_nodes = []
        if has_skin:
            # Node 0 = Root container, Node 1 = Skinned mesh node, Nodes 2.. = Bone nodes
            root_idx = len(self.nodes)
            mesh_node_idx = root_idx + 1
            bone_start_idx = root_idx + 2

            world_mats = _compute_world_matrices(bones)
            inv_bind_mats = []
            for wm in world_mats:
                inv = np.linalg.inv(wm).astype(np.float32)
                # glTF stores matrices in column-major order!
                inv_bind_mats.append(inv.T.reshape(16))
            ibm_arr = np.asarray(inv_bind_mats, dtype=np.float32)
            ibm_acc = self._add_accessor(ibm_arr, 5126, "MAT4")

            joint_node_indices = [bone_start_idx + i for i in range(len(bones))]
            skin_idx = len(self.skins)
            self.skins.append({
                "name": f"{name}_skin",
                "inverseBindMatrices": ibm_acc,
                "joints": joint_node_indices,
                "skeleton": bone_start_idx,
            })

            # Build children lists for bones
            bone_children = [[] for _ in range(len(bones))]
            root_bone_indices = []
            for i, b in enumerate(bones):
                p = b.get("parent", -1)
                if p >= 0:
                    bone_children[p].append(bone_start_idx + i)
                else:
                    root_bone_indices.append(bone_start_idx + i)

            # Root container node
            self.nodes.append({
                "name": f"{name}_root",
                "children": [mesh_node_idx] + root_bone_indices,
            })
            # Mesh node with skin
            self.nodes.append({
                "name": f"{name}_mesh",
                "mesh": mesh_idx,
                "skin": skin_idx,
            })
            # Bone nodes
            for i, b in enumerate(bones):
                bnode = {
                    "name": b["name"],
                    "translation": [float(v) for v in b["translation"]],
                }
                if bone_children[i]:
                    bnode["children"] = bone_children[i]
                self.nodes.append(bnode)

            scene_nodes.append(root_idx)
        else:
            node_idx = len(self.nodes)
            self.nodes.append({
                "name": name,
                "mesh": mesh_idx,
            })
            scene_nodes.append(node_idx)

        bin_data = _pad4(b"".join(self.bin_chunks), b"\x00")
        gltf = {
            "asset": {"version": "2.0", "generator": "YukiOceanSculptor 1.0"},
            "scene": 0,
            "scenes": [{"name": name, "nodes": scene_nodes}],
            "nodes": self.nodes,
            "meshes": self.meshes,
            "materials": self.materials,
            "accessors": self.accessors,
            "bufferViews": self.buffer_views,
            "buffers": [{"byteLength": len(bin_data)}],
        }
        if self.skins:
            gltf["skins"] = self.skins
        if self.textures:
            gltf["textures"] = self.textures
            gltf["images"] = self.images
            gltf["samplers"] = self.samplers

        json_bytes = _pad4(json.dumps(gltf, separators=(",", ":")).encode("utf-8"), b" ")
        total_len = 12 + 8 + len(json_bytes) + 8 + len(bin_data)
        header = struct.pack("<III", 0x46546C67, 2, total_len)
        json_chunk = struct.pack("<II", len(json_bytes), 0x4E4F534A) + json_bytes
        bin_chunk = struct.pack("<II", len(bin_data), 0x004E4942) + bin_data
        return header + json_chunk + bin_chunk

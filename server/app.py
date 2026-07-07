"""
Flask API for the eWardrobe avatar pipeline — the HTTP layer the mobile app
(`mobile/`) talks to. Wraps `avatar_pipeline.controller` (Phase A: Models
1-4) and `avatar_pipeline.pipeline_types` (Phase B: Model 5).

Two modes, selected by the AVATAR_PIPELINE_MOCK env var (default "1"):

- mock (default): Phase A is computed by `server.mock_pipeline` — TF-free
  rule-based body shape, a canonical standing pose, real face/skin-tone
  color matching, and the programmatic paper-doll renderer. Lets the API and
  the mobile app run end-to-end on a machine without TensorFlow or trained
  model artifacts.
- real (AVATAR_PIPELINE_MOCK=0): Phase A loads the trained Models 1/3/4 +
  MoveNet via `controller.load_pipeline_models()` (requires TensorFlow and
  `saved_models/`, see avatar_pipeline/README.md).

Phase B (`POST /api/avatars/<id>/tryon`) always uses the real Model 5 TPS
warp via `pipeline_types.dress_avatar` — it has no TensorFlow dependency in
either mode.

Also serves the AI try-on + image-to-3D pipeline (`/api/ai-tryon/...`, see
`server/ai_tryon/`) — a separate, simpler flow that sends a person photo and
a clothing photo to Gemini for a 2D try-on image, then to a pluggable
image-to-3D provider for a `.glb` avatar. Controlled by AI_TRYON_MOCK (default
"1") and IMAGE_TO_3D_PROVIDER (default "mock"), both of which need no API keys.

Run:
    python -m server.app                          # mock mode, :5000
    AVATAR_PIPELINE_MOCK=0 python -m server.app    # real models (needs TF)
"""

import base64
import io
import os
import re
import time

import numpy as np
from flask import Flask, Response, jsonify, request
from PIL import Image, UnidentifiedImageError

from avatar_pipeline.model5_tryon.predict import GARMENT_LANDMARKS
from avatar_pipeline.model6_body3d.face_customization import apply_face_customization
from avatar_pipeline.pipeline_types import ClothingItem, dress_avatar
from server import storage, users
from server.ai_tryon import ai_session_storage, gemini_client, image_to_3d
from server.ai_tryon.gemini_client import generate_tryon_image
from server.ai_tryon.image_to_3d import get_provider

EMAIL_PATTERN = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")

# How long POST /api/ai-tryon/<id>/avatar3d will poll a processing
# image-to-3D job before giving up (MockImage23DProvider is always "ready"
# immediately, so this only matters for real providers, which commonly take
# a few minutes - override with IMAGE_TO_3D_TIMEOUT_S if needed).
IMAGE_TO_3D_TIMEOUT_S = int(os.environ.get("IMAGE_TO_3D_TIMEOUT_S", "300"))
IMAGE_TO_3D_POLL_INTERVAL_S = 2

MOCK = os.environ.get("AVATAR_PIPELINE_MOCK", "1") != "0"

if MOCK:
    from server.mock_pipeline import build_avatar as _build_avatar

    def build_avatar(photo, bust, waist, hips, height):
        return _build_avatar(photo, bust, waist, hips, height)
else:
    from avatar_pipeline.controller import build_avatar as _build_avatar, load_pipeline_models

    _models = load_pipeline_models(os.environ.get("AVATAR_SAVED_MODELS_DIR", "saved_models"))

    def build_avatar(photo, bust, waist, hips, height):
        return _build_avatar(_models, photo, bust, waist, hips, height)


app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024  # 16 MB


@app.after_request
def add_cors_headers(response):
    response.headers["Access-Control-Allow-Origin"] = "*"
    response.headers["Access-Control-Allow-Headers"] = "Content-Type"
    response.headers["Access-Control-Allow-Methods"] = "GET, POST, OPTIONS"
    return response


def _image_to_data_uri(image):
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    encoded = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def _read_image(file_storage, mode):
    try:
        return np.array(Image.open(file_storage.stream).convert(mode))
    except UnidentifiedImageError:
        return None


def _read_image_pil(file_storage):
    try:
        return Image.open(file_storage.stream).convert("RGB")
    except UnidentifiedImageError:
        return None


def _image_to_png_bytes(image):
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return buf.getvalue()


def _parse_measurements(form):
    values = {}
    for key in ("bust", "waist", "hips", "height"):
        raw = form.get(key)
        if raw is None:
            raise ValueError(f"'{key}' is required")
        try:
            values[key] = float(raw)
        except ValueError:
            raise ValueError(f"'{key}' must be a number")
        if values[key] <= 0:
            raise ValueError(f"'{key}' must be positive")
    return values


_body_shape_artifacts = None


def _get_body_shape_artifacts():
    """Lazily loads Model 1's trained artifacts on first use. Deliberately
    separate from the AVATAR_PIPELINE_MOCK/load_pipeline_models() machinery
    above: that loads Models 1+3+4+MoveNet together and requires all of their
    saved_models/ artifacts to exist, but only Model 1 is actually trained
    today. Importing tensorflow lazily (inside this function, not at module
    load time) preserves mock mode's "runs without TensorFlow installed"
    promise for the rest of this file - this route is the only one that
    requires it, and only once actually called."""
    global _body_shape_artifacts
    if _body_shape_artifacts is None:
        from avatar_pipeline.model1_body_shape.predict import load_artifacts
        _body_shape_artifacts = load_artifacts(
            os.environ.get("BODY_SHAPE_MODEL_DIR", "saved_models/model1_body_shape")
        )
    return _body_shape_artifacts


@app.route("/api/predict-body-shape", methods=["POST"])
def predict_body_shape_route():
    """Runs Model 1's trained measurement-only MLP directly on
    bust/waist/hips/height - independent of AVATAR_PIPELINE_MOCK, and with no
    dependency on Models 3/4/6 (whose artifacts don't exist yet). Body:
    {"bust": ..., "waist": ..., "hips": ..., "height": ...} (JSON, cm).
    """
    from avatar_pipeline.model1_body_shape.predict import predict_body_shape

    body = request.get_json(silent=True) or {}
    try:
        measurements = _parse_measurements(body)
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400

    model, scaler, config = _get_body_shape_artifacts()
    result = predict_body_shape(model_dir=None, model=model, scaler=scaler, config=config, **measurements)
    return jsonify(result)


@app.route("/api/health")
def health():
    return jsonify({"status": "ok", "mock": MOCK})


@app.route("/api/ai-tryon/config")
def ai_tryon_config():
    """Exposes the AI try-on pipeline's runtime config so the mobile app can
    show *why* it's getting mock output instead of a real Gemini image or
    Meshy avatar. Never exposes GEMINI_API_KEY / IMAGE_TO_3D_API_KEY values -
    only whether they're set.
    """
    return jsonify({
        "ai_tryon_mock": gemini_client.MOCK,
        "gemini_model": gemini_client.GEMINI_MODEL,
        "gemini_api_key_present": gemini_client.GEMINI_API_KEY is not None,
        "image_to_3d_provider": image_to_3d.PROVIDER,
        "image_to_3d_timeout_s": IMAGE_TO_3D_TIMEOUT_S,
        "image_to_3d_api_key_present": image_to_3d.IMAGE_TO_3D_API_KEY is not None,
    })


@app.route("/api/users/email", methods=["POST"])
def submit_email():
    body = request.get_json(silent=True)
    email = (body or {}).get("email")
    if not isinstance(email, str) or not EMAIL_PATTERN.match(email.strip()):
        return jsonify({"error": "'email' must be a valid email address"}), 400

    users.save_email(email.strip())

    return jsonify({"status": "ok"})


@app.route("/api/avatars", methods=["POST"])
def create_avatar():
    photo_file = request.files.get("photo")
    if photo_file is None:
        return jsonify({"error": "'photo' file is required"}), 400

    try:
        measurements = _parse_measurements(request.form)
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400

    photo = _read_image(photo_file, "RGB")
    if photo is None:
        return jsonify({"error": "'photo' could not be read as an image"}), 400

    try:
        avatar_result = build_avatar(photo, **measurements)
    except ValueError as exc:
        # e.g. Model 3 found no face in the photo (real mode)
        return jsonify({"error": str(exc)}), 422

    avatar_id = storage.create(avatar_result)

    return jsonify({
        "avatar_id": avatar_id,
        "avatar_image": _image_to_data_uri(avatar_result.avatar_rgba),
        "body_shape": avatar_result.body_shape,
        "body_shape_confidence": avatar_result.body_shape_confidence,
        "skin_tone": avatar_result.skin_tone_result,
        "avatar_mesh_url": f"/api/avatars/{avatar_id}/mesh.glb",
        "body3d_params": avatar_result.body3d_params,
        "gender": avatar_result.gender,
        "facial_analysis": avatar_result.facial_analysis,
    })


@app.route("/api/avatars/<avatar_id>", methods=["GET"])
def get_avatar(avatar_id):
    avatar_result = storage.get(avatar_id)
    if avatar_result is None:
        return jsonify({"error": "unknown avatar_id"}), 404

    return jsonify({
        "avatar_id": avatar_id,
        "avatar_image": _image_to_data_uri(avatar_result.avatar_rgba),
        "body_shape": avatar_result.body_shape,
        "body_shape_confidence": avatar_result.body_shape_confidence,
        "skin_tone": avatar_result.skin_tone_result,
        "avatar_mesh_url": f"/api/avatars/{avatar_id}/mesh.glb",
        "body3d_params": avatar_result.body3d_params,
        "gender": avatar_result.gender,
        "facial_analysis": avatar_result.facial_analysis,
    })


@app.route("/api/avatars/<avatar_id>/customize-face", methods=["POST"])
def customize_face(avatar_id):
    avatar_result = storage.get(avatar_id)
    if avatar_result is None:
        return jsonify({"error": "unknown avatar_id"}), 404

    features = request.get_json(silent=True)
    if not features:
        return jsonify({"error": "JSON body required"}), 400

    # If faceImage is provided, decode the full selfie and generate
    # approximate landmarks for Delaunay-triangulation face-texture warping
    # (see face_texture_builder.py).
    selfie_rgb = None
    landmarks_2d = None
    face_image_b64 = features.get("faceImage")
    if face_image_b64:
        try:
            raw = base64.b64decode(face_image_b64, validate=True)
            selfie_rgb = np.array(Image.open(io.BytesIO(raw)).convert("RGB"), dtype=np.uint8)
            from avatar_pipeline.model6_body3d.face_features import estimate_face_landmarks
            landmarks_2d = estimate_face_landmarks(selfie_rgb)
        except Exception:
            # Non-critical: fall through to centre-paste method
            pass

    try:
        gender_override = features.get("gender") if features.get("gender") in ("male", "female") else None
        updated = apply_face_customization(
            avatar_result, features,
            selfie_rgb=selfie_rgb,
            landmarks_2d=landmarks_2d,
            blend_mode="feather",
            gender_override=gender_override,
        )
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400

    storage.update(avatar_id, updated)

    return jsonify({
        "avatar_mesh_url": f"/api/avatars/{avatar_id}/mesh.glb",
        "face_texture_url": f"/api/avatars/{avatar_id}/face-texture.png",
    })


@app.route("/api/avatars/<avatar_id>/face-texture.png", methods=["GET"])
def get_avatar_face_texture(avatar_id):
    avatar_result = storage.get(avatar_id)
    if avatar_result is None:
        return jsonify({"error": "unknown avatar_id"}), 404

    from pygltflib import GLTF2
    try:
        gltf = GLTF2.load_from_bytes(avatar_result.avatar_mesh_glb)
        blob = gltf.binary_blob() or b""
        for mesh in gltf.meshes:
            for prim in mesh.primitives:
                if prim.material is None:
                    continue
                material = gltf.materials[prim.material]
                pbr = material.pbrMetallicRoughness
                if pbr and pbr.baseColorTexture is not None:
                    texture = gltf.textures[pbr.baseColorTexture.index]
                    image = gltf.images[texture.source]
                    if image.bufferView is not None:
                        bv = gltf.bufferViews[image.bufferView]
                        png_bytes = blob[bv.byteOffset: bv.byteOffset + bv.byteLength]
                        return Response(png_bytes, mimetype="image/png")
    except Exception:
        pass
    return jsonify({"error": "no face texture in this avatar"}), 404


@app.route("/api/avatars/<avatar_id>/mesh.glb", methods=["GET"])
def get_avatar_mesh(avatar_id):
    avatar_result = storage.get(avatar_id)
    if avatar_result is None:
        return jsonify({"error": "unknown avatar_id"}), 404

    return Response(avatar_result.avatar_mesh_glb, mimetype="model/gltf-binary")


@app.route("/api/avatars/<avatar_id>/tryon", methods=["POST"])
def tryon(avatar_id):
    # Clothing try-on (Model 5) is permanently disabled — the TPS warp
    # produces distorted, unusable output.  The 3D avatar pipeline (Models
    # 1/3/4/6) is the supported path.
    return jsonify({"error": "clothing try-on is disabled"}), 501
    # --- original implementation (kept for reference) ---
    # avatar_result = storage.get(avatar_id)
    # if avatar_result is None:
    #     return jsonify({"error": "unknown avatar_id"}), 404
    # clothing_file = request.files.get("clothing")
    # if clothing_file is None:
    #     return jsonify({"error": "'clothing' file is required"}), 400
    # category = request.form.get("category", "upper_body")
    # if category not in GARMENT_LANDMARKS:
    #     return jsonify({
    #         "error": f"'category' must be one of {sorted(GARMENT_LANDMARKS)}",
    #     }), 400
    # clothing_rgba = _read_image(clothing_file, "RGBA")
    # if clothing_rgba is None:
    #     return jsonify({"error": "'clothing' could not be read as an image"}), 400
    # clothing_item = ClothingItem(
    #     rgb=clothing_rgba[..., :3],
    #     mask=clothing_rgba[..., 3],
    #     category=category,
    # )
    # dressed = dress_avatar(avatar_result, clothing_item)
    # return jsonify({"dressed_image": _image_to_data_uri(dressed)})


@app.route("/api/ai-tryon", methods=["POST"])
def create_ai_tryon():
    person_file = request.files.get("person_photo")
    clothing_files = request.files.getlist("clothing_photo")
    if person_file is None:
        return jsonify({"error": "'person_photo' file is required"}), 400
    if not clothing_files:
        return jsonify({"error": "at least one 'clothing_photo' file is required"}), 400

    person_image = _read_image_pil(person_file)
    if person_image is None:
        return jsonify({"error": "'person_photo' could not be read as an image"}), 400

    clothing_images = []
    clothing_names = []
    for index, clothing_file in enumerate(clothing_files):
        clothing_image = _read_image_pil(clothing_file)
        if clothing_image is None:
            return jsonify({"error": f"'clothing_photo' #{index + 1} could not be read as an image"}), 400
        clothing_images.append(_image_to_png_bytes(clothing_image))
        clothing_names.append(clothing_file.filename or f"clothing_{index}.jpg")

    try:
        generated_bytes = generate_tryon_image(
            _image_to_png_bytes(person_image), clothing_images
        )
        generated_image = Image.open(io.BytesIO(generated_bytes)).convert("RGB")
    except Exception as exc:
        return jsonify({"error": f"AI try-on generation failed: {exc}"}), 502

    tryon_id = ai_session_storage.create_session(
        _image_to_png_bytes(generated_image), clothing_photos=clothing_names
    )

    return jsonify({
        "tryon_id": tryon_id,
        "generated_image_url": f"/api/ai-tryon/{tryon_id}/image.png",
    })


@app.route("/api/ai-tryon/<tryon_id>/image.png", methods=["GET"])
def get_ai_tryon_image(tryon_id):
    image_bytes = ai_session_storage.get_generated_image(tryon_id)
    if image_bytes is None:
        return jsonify({"error": "unknown tryon_id"}), 404

    return Response(image_bytes, mimetype="image/png")


@app.route("/api/ai-tryon/<tryon_id>/avatar3d", methods=["POST"])
def create_ai_avatar_3d(tryon_id):
    generated_image = ai_session_storage.get_generated_image(tryon_id)
    if generated_image is None:
        return jsonify({"error": "unknown tryon_id"}), 404

    try:
        provider = get_provider()
        job_id = provider.create_job(generated_image)

        deadline = time.monotonic() + IMAGE_TO_3D_TIMEOUT_S
        status = provider.get_job_status(job_id)
        while status == "processing":
            if time.monotonic() > deadline:
                return jsonify({"error": "image-to-3D generation timed out"}), 504
            time.sleep(IMAGE_TO_3D_POLL_INTERVAL_S)
            status = provider.get_job_status(job_id)

        if status != "ready":
            return jsonify({"error": "image-to-3D generation failed"}), 502

        glb_bytes = provider.get_result_glb(job_id)
    except Exception as exc:
        return jsonify({"error": f"image-to-3D generation failed: {exc}"}), 502

    ai_session_storage.save_avatar_glb(tryon_id, glb_bytes)

    return jsonify({"avatar_mesh_url": f"/api/ai-tryon/{tryon_id}/avatar.glb"})


@app.route("/api/ai-tryon/<tryon_id>/avatar.glb", methods=["GET"])
def get_ai_avatar_glb(tryon_id):
    glb_bytes = ai_session_storage.get_avatar_glb(tryon_id)
    if glb_bytes is None:
        return jsonify({"error": "unknown tryon_id, or its 3D avatar hasn't been generated yet"}), 404

    return Response(glb_bytes, mimetype="model/gltf-binary")


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)), debug=True)

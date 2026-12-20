SmartRoad AI | GenAI and RAG
Extract this ZIP. In its directory run python -m http.server 8080 --bind 127.0.0.1
Open http://127.0.0.1:8080 in a desktop browser.
Use the fictional guide, then click Find evidence and Generate answer.
The browser downloads model files from Hugging Face and a WebAssembly runtime from jsDelivr on first use. Allow about 210 MB. The app does not upload the document or field notes. Non-confidential test data only.
Model: https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct
Libraries: pdfjs-dist 4.10.38 and @huggingface/transformers 3.7.2 (Apache 2.0). ONNX Runtime Web (MIT).
The field queue is temporary. Export before closing. Review every answer against its source. No safety-critical use.

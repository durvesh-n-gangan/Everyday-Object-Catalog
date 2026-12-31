# Docker image: how it is made, run and pushed

The image is one package with everything the search website needs: Python, the libraries, our code, the
trained models, the photos and CLIP. A computer with Docker can run it without installing anything else.

Three words to know:

- **Dockerfile**: the recipe, a text file ([Dockerfile.serve](Dockerfile.serve)).
- **Image**: the finished package made from the recipe.
- **Container**: a running copy of the image.

## 1. Set up once

Install Docker Desktop, open it and accept its license. It must be running for every command below.
If the terminal says `docker: command not found`, run this in that terminal:

```bash
export PATH="$PATH:/Applications/Docker.app/Contents/Resources/bin"
```

Run the other commands from the project folder. It must have `artifacts/`, which holds the models and is
not in git.

## 2. Build the image

```bash
docker build -f docker/Dockerfile.serve -t object-search .
```

- `-f docker/Dockerfile.serve` is the recipe to use.
- `-t object-search` is the name of the image.
- `.` means "take the files from this folder".

The first build takes about 7 minutes, mostly for downloading PyTorch. Later builds reuse the finished
steps and take about 20 seconds. The image uses 3.3 GB on disk, and about 1 GB is downloaded or uploaded.

What the recipe does, in order:

1. Starts from a small Linux with Python 3.12.
2. Adds `uv` and installs the exact library versions from `uv.lock`, with PyTorch for computers without a
   graphics card.
3. Copies and installs our code from `src`.
4. Creates a user called `app`, so the server does not run as the administrator.
5. Copies the photos, the trained models, the search index and CLIP, and gives them to `app`.
6. Adds a health check and the command that starts the server.

[Dockerfile.serve.dockerignore](Dockerfile.serve.dockerignore) lists the only files Docker may see, so
nothing else in the folder ends up in the image.

## 3. Run it

```bash
export OBJSEARCH_API_KEY="$(openssl rand -hex 16)"; echo "$OBJSEARCH_API_KEY"
```

```bash
docker run --rm -p 127.0.0.1:8000:8000 -e OBJSEARCH_API_KEY object-search
```

- The first command makes a random key and shows it. The server does not start without one.
- `--rm` deletes the container when it stops. The image stays.
- `-p 127.0.0.1:8000:8000` opens port 8000 to this computer only.
- `-e OBJSEARCH_API_KEY` passes the key to the container.

After a few seconds, open http://127.0.0.1:8000/ui and enter the key at the first search. Stop the server
with Ctrl+C.

## 4. Test it

In a second terminal, with the same key set:

```bash
curl http://127.0.0.1:8000/v1/health
```

```bash
curl -H "X-API-Key: $OBJSEARCH_API_KEY" -F image=@images/Team12_Bathroom_Bucket_001.jpg http://127.0.0.1:8000/v1/predict
```

The first answers `"status":"ok"`, the second `"class_label":"bathroom_bucket"`.

This runs the project's own test in a container with no internet:

```bash
docker run -d --name api --network none -e OBJSEARCH_API_KEY object-search
```

```bash
docker cp tests/smoke_request.py api:/tmp/smoke_request.py
```

```bash
docker exec api python /tmp/smoke_request.py
```

```bash
docker rm -f api
```

## 5. Push it to GitHub

GitHub keeps images in its container registry, `ghcr.io`, apart from the code. Keep this package
**private**: it contains the class photos and the trained models.

Log in once. The password is a GitHub token (classic) with the `write:packages` permission, made at
https://github.com/settings/tokens/new?scopes=write:packages. Never put the token in a file or a chat.

```bash
docker login ghcr.io -u durvesh-n-gangan
```

Build for Intel/AMD and for ARM (Apple silicon) computers under the GitHub name, then push:

```bash
docker buildx build --platform linux/amd64,linux/arm64 -f docker/Dockerfile.serve -t ghcr.io/durvesh-n-gangan/object-search:0.1.0 -t ghcr.io/durvesh-n-gangan/object-search:latest .
```

```bash
docker push ghcr.io/durvesh-n-gangan/object-search:0.1.0
```

```bash
docker push ghcr.io/durvesh-n-gangan/object-search:latest
```

`0.1.0` is the version and `latest` points to the newest one. Use a new version number for each new image.
The package is then listed at https://github.com/durvesh-n-gangan?tab=packages.

## 6. Use it on another computer

Log in as above (a token with `read:packages` is enough), set a key as in step 3, then:

```bash
docker run --rm -p 127.0.0.1:8000:8000 -e OBJSEARCH_API_KEY ghcr.io/durvesh-n-gangan/object-search:latest
```

Docker downloads the image the first time.

## 7. Run it on Kubernetes (optional)

Docker runs one container when told to. Kubernetes keeps a chosen number of copies running and replaces a
copy that stops. [k8s/object-search.yaml](../k8s/object-search.yaml) asks for two copies (**pods**) and one
address in front of them (a **service**).

In Docker Desktop, open Settings > Kubernetes, turn on "Enable Kubernetes", choose Kubeadm and apply. The
image from step 2 must be on this computer. Make a key and store it in the cluster as a **secret**, once:

```bash
kubectl create secret generic object-search-key --from-literal=OBJSEARCH_API_KEY="$(openssl rand -hex 16)"
```

Start the app and list its pods. Both should show `1/1` after a few seconds:

```bash
kubectl apply -f k8s/object-search.yaml
```

```bash
kubectl get pods
```

Show the key, open the connection and go to http://127.0.0.1:8000/ui. Ctrl+C closes the connection; the app
keeps running:

```bash
kubectl get secret object-search-key -o jsonpath='{.data.OBJSEARCH_API_KEY}' | base64 -d; echo
```

```bash
kubectl port-forward service/object-search 8000:8000
```

| Command | What it does |
|---|---|
| `kubectl delete pod NAME` | deletes one copy; a new one takes its place |
| `kubectl scale deployment/object-search --replicas=3` | runs three copies (about 600 MB of memory each) |
| `kubectl logs deployment/object-search` | shows what one copy printed |
| `kubectl rollout restart deployment/object-search` | starts new copies, for example after building a new image |
| `kubectl delete -f k8s/object-search.yaml` | stops the app; the key stays |

Each copy counts the rate limit on its own.

## Useful commands

| Command | What it does |
|---|---|
| `docker images` | lists the images on this computer |
| `docker ps` | lists the running containers |
| `docker logs NAME` | shows what a container printed |
| `docker stop NAME` | stops a container |
| `docker rmi object-search` | deletes the image from this computer |

## A problem we hit

The first image with the real models stopped with `Permission denied` on CLIP's `model.safetensors`. On the
Mac only its owner could read that file, `COPY` kept that permission, and the server runs as `app`.
`COPY --chown=app:app` fixed it, and GitHub's test now uses files with the same permission.

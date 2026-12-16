# Local captions on the test host

Run as the Lab user on the test host with the Lab SSD mounted and a labd build that supports
`-local-caption-port`. The [official Qwen files](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct-GGUF/tree/main)
need 1.93 GB plus space for the CPU image. No Hugging Face account is needed.
The script checks file sizes and GGUF headers. If upstream changes a file,
check its new size before updating the script.

```sh
cd ~/lab-systems/deploy/local-caption
./download.sh
../lab-podman pull ghcr.io/ggml-org/llama.cpp:server
install -Dm644 lab-local-caption.service ~/.config/systemd/user/lab-local-caption.service
systemctl --user daemon-reload
systemctl --user enable --now lab-local-caption.service
journalctl --user -u lab-local-caption.service -n 60 --no-pager
ss -ltn 'sport = :18139'
curl --noproxy '*' -fsS http://127.0.0.1:18139/health
curl --noproxy '*' -fsS http://127.0.0.1:18139/v1/models
```

Check CPU placement for both files in the log. The only listener on 18139
must be `127.0.0.1:18139`. Host networking shares labd's loopback; other
local users can also reach the server. Wait for health `ok` (503 while
loading) and model ID `qwen3-vl`. The service uses the local image and
read-only files. It does not pull on restart.

Enable the local option without changing the remote enhancer:

```sh
install -Dm644 labd.service.d/local-caption.conf ~/.config/systemd/user/labd.service.d/local-caption.conf
systemctl --user daemon-reload
systemctl --user restart labd.service
```

Test one saved image with **Suggest with local Qwen VL** in Training → Images.
The port setting enables the option even if the server is down.

To disable it and keep the files:

```sh
rm ~/.config/systemd/user/labd.service.d/local-caption.conf
systemctl --user daemon-reload
systemctl --user restart labd.service
systemctl --user disable --now lab-local-caption.service
```

# Lambda Labs GPU boxes

Helpers for checking Lambda Labs GPU availability and launching/terminating an
instance. Configured through `.env` (see `.env.example`).

## Prerequisites

- `LAMBDA_API_KEY` in `.env` (https://cloud.lambdalabs.com/api-keys)
- An SSH key registered at https://cloud.lambdalabs.com/ssh-keys, its name in
  `LAMBDA_SSH_KEY_NAME`, and the matching private key available locally
  (ssh agent, or `LAMBDA_SSH_KEY_FILE`)

## Usage

```bash
./scripts/lambda/list_instances.sh     # what's running + what's available and at what price
./scripts/lambda/setup_instance.sh     # launch a box (checks capacity, falls back region, waits until active)
./scripts/lambda/get_instance_ip.sh    # print the IP of the first active instance
ssh ubuntu@<ip>                        # log in directly
./scripts/lambda/terminate_instance.sh # stop paying
```

If the `makefile` extra was also selected, these are available as
`make lambda-list`, `make lambda-up`, `make lambda-ip`, and
`make lambda-terminate`.

## Configuring the box

`LAMBDA_INSTANCE_TYPE` and `LAMBDA_REGION` in `.env` pick what gets launched.
Run `list_instances.sh` first to see which instance types currently have
capacity and in which regions — `setup_instance.sh` also checks this itself
and falls back to the first available region if the one you asked for has no
capacity.

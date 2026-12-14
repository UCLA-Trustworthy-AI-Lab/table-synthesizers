#!/usr/bin/env bash
# Protect main with the ruleset in .github/rulesets/main.json.
#
# The ruleset makes every change to main go through a PR whose CI stages
# pass. The status-doc bot (the model-status job in ci-cd.yaml) pushes to
# main directly, so it needs a bypass. GitHub does not accept the Actions
# bot as a bypass actor, so the bot pushes with a deploy key instead:
#
#   1. Make the "model-status" environment. Only main can use it.
#   2. Make a deploy key with write access, if it does not exist.
#      Its private key goes only into that environment's secret
#      MODEL_STATUS_DEPLOY_KEY. It is not kept on this machine.
#   3. Make or update the ruleset (deploy keys can bypass it).
#
# Run it again after you change main.json. It changes only what it owns.
# You must be a repository admin. Usage: scripts/protect_main.sh [owner/repo]
set -euo pipefail

REPO="${1:-$(gh repo view --json nameWithOwner --jq .nameWithOwner)}"
ENV_NAME="model-status"
KEY_TITLE="model-status-bot"
RULESET_FILE="$(dirname "$0")/../.github/rulesets/main.json"
RULESET_NAME="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["name"])' "$RULESET_FILE")"

echo "1. Environment $ENV_NAME (main only)"
gh api -X PUT "repos/$REPO/environments/$ENV_NAME" --input - >/dev/null <<'JSON'
{"deployment_branch_policy": {"protected_branches": false, "custom_branch_policies": true}}
JSON
if ! gh api "repos/$REPO/environments/$ENV_NAME/deployment-branch-policies" \
     --jq '.branch_policies[].name' | grep -qx main; then
  gh api -X POST "repos/$REPO/environments/$ENV_NAME/deployment-branch-policies" \
    -f name=main -f type=branch >/dev/null
fi

echo "2. Deploy key $KEY_TITLE"
if gh api "repos/$REPO/keys" --jq '.[].title' | grep -qx "$KEY_TITLE"; then
  echo "   exists; not changed"
else
  tmp="$(mktemp -d)"
  trap 'rm -rf "$tmp"' EXIT
  ssh-keygen -q -t ed25519 -N "" -C "$KEY_TITLE" -f "$tmp/key"
  gh api -X POST "repos/$REPO/keys" -f title="$KEY_TITLE" \
    -f key="$(cat "$tmp/key.pub")" -F read_only=false >/dev/null
  gh secret set MODEL_STATUS_DEPLOY_KEY --repo "$REPO" --env "$ENV_NAME" < "$tmp/key"
  echo "   made; private key stored only in the $ENV_NAME secret"
fi

echo "3. Ruleset \"$RULESET_NAME\""
id="$(gh api "repos/$REPO/rulesets" --jq ".[] | select(.name == \"$RULESET_NAME\") | .id")"
if [ -n "$id" ]; then
  gh api -X PUT "repos/$REPO/rulesets/$id" --input "$RULESET_FILE" >/dev/null
  echo "   updated (id $id)"
else
  id="$(gh api -X POST "repos/$REPO/rulesets" --input "$RULESET_FILE" --jq .id)"
  echo "   made (id $id)"
fi

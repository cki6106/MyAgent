# GitHub Setup Checklist

## Repo
- [ ] `gh auth status` passes
- [ ] Create/select repo: `gh repo create <name> --private --source=. --remote=origin --push`
  - Or use existing: set `REPO="owner/repo-name"`

## Branches
- [ ] `git branch -M main`
- [ ] `git push -u origin main`
- [ ] `gh repo edit --default-branch main`
- [ ] `git checkout -b develop`
- [ ] `git push -u origin develop`

## Branch protection for `main`
- [ ] `gh api repos/{owner}/{repo}/branches/main/protection --method PUT -f required_status_checks='{"strict":true,"contexts":["ci/build"]}' -f enforce_admins=true -f required_pull_request_reviews='{"required_approving_review_count":1}' -f restrictions=null -f allow_force_pushes=false -f allow_deletions=false`

## CI
- [ ] Create `.github/workflows/ci.yml` with build/test job
- [ ] `git add .github/workflows/ci.yml`
- [ ] `git commit -m "chore: add CI workflow"`
- [ ] `git push origin main`

# Local Git and research data policy

The workspace initializer does not initialize Git, commit, push, or modify the Git index.
The ignore block prevents newly untracked local data, outputs, model weights, external source trees and archival files from being added accidentally. It does not untrack files already in Git.

Review `git status --short`, `git ls-files`, existing remotes, and the effective ignore rules before any commit. Do not use `git add .` without reviewing the resulting changes. Track new code, small configurations, tests and appropriate documentation selectively.

Keep release manifests, external repository revisions, license information, and independent backups outside any public upload workflow. Review university/project intellectual-property obligations and dataset/dependency licenses before commercial use or sharing.

The initializer preserves the existing root README. The original `.gitignore` bytes are backed up under `archive/workspace_setup_v1/gitignore.before` if a managed block is appended.

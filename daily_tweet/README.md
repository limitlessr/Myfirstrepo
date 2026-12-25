# Daily tweet

Writes one tweet a day about AI and agents with Claude and web search, checks
it, and posts it to X. It runs from `.github/workflows/daily-tweet.yml`.

## Setup

1. At developer.x.com, create an app with **Read and write** permission and
   add credits. Set the permission *before* generating the access token.
2. On X, turn on the **Automated** label for the account (Settings > Your
   account > Automation).
3. In this repository, open Settings > Secrets and variables > Actions, and
   add these **secrets**:

   | Secret | Where it comes from |
   |---|---|
   | `ANTHROPIC_API_KEY` | platform.claude.com |
   | `X_API_KEY`, `X_API_SECRET` | X app, consumer keys |
   | `X_ACCESS_TOKEN`, `X_ACCESS_TOKEN_SECRET` | X app, access token for the posting account |

4. The workflow file must be on the default branch: GitHub only runs schedules
   from there.
5. Open Actions > Daily tweet > Run workflow. Leave the box unticked to see a
   draft; tick it to post for real. To post your own words, such as a test
   tweet, fill in the text box as well; these are not saved in the history.
6. When you are happy, add the repository **variable** `TWEETS_LIVE` = `true`.
   Daily posting starts. Any other value stops it.

This repository is public, so drafts in the Actions logs are public too.

## Changing it

- Voice and audience: `style.md`
- Theme for each weekday: `THEMES` in `main.py`
- Time of day: `cron` and `timezone` in the workflow

## Safeguards

A draft is rejected if it is too long, contains a link or @mention, repeats an
earlier tweet, or cites a source that was not in the search results. After three
rejections nothing is posted. These checks do not prove a tweet is true, so
look over what gets posted.

Only one live post is made per UTC day. If a run posts but fails to save
`history.json`, add that tweet by hand before running again.

## Tests

```bash
pip install -r daily_tweet/requirements.txt pytest
python -m pytest tests/test_daily_tweet.py
```

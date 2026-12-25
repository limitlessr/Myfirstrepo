# Daily tweet

Writes one tweet a day about AI and agents with Claude and web search, checks
it, and posts it to X. It runs from `.github/workflows/daily-tweet.yml`.

## Setup

1. At developer.x.com, create an app with **Read and write** permission, as a
   web app or bot, and add credits. Then generate **OAuth 2.0** tokens. They
   must include the `tweet.write` and `offline.access` scopes.
2. On X, turn on the **Automated** label for the account (Settings > Your
   account > Automation).
3. In this repository, open Settings > Secrets and variables > Actions, and
   add these **secrets**:

   | Secret | Where it comes from |
   |---|---|
   | `ANTHROPIC_API_KEY` | platform.claude.com |
   | `X_CLIENT_ID`, `X_CLIENT_SECRET` | X app, OAuth 2.0 keys |
   | `X_REFRESH_TOKEN` | X app, the refresh token shown with the OAuth 2.0 access token |

4. The workflow file must be on the default branch: GitHub only runs schedules
   from there.
5. Open Actions > Daily tweet > Run workflow. Leave the box unticked to see a
   draft; tick it to post for real. To post your own words, such as a test
   tweet, fill in the text box as well; these are not saved in the history.
6. When you are happy, add the repository **variable** `TWEETS_LIVE` = `true`.
   Daily posting starts. Any other value stops it.

This repository is public, so drafts in the Actions logs are public too.

## The X login

An X access token lasts two hours, so each live run uses the refresh token to
get a new one. X can replace the refresh token at the same time, so the latest
one is saved in `token.enc`, encrypted with a key derived from
`X_CLIENT_SECRET`. That secret must stay private.

If the login stops working, generate new OAuth 2.0 tokens and update
`X_REFRESH_TOKEN`. The bot then uses the new one.

## Changing it

- Voice and audience: `style.md`
- Theme for each weekday: `THEMES` in `main.py`
- Time of day: `cron` and `timezone` in the workflow

## Safeguards

A draft is rejected if it is too long, contains a link or @mention, repeats an
earlier tweet, or cites a source that was not in the search results. After three
rejections nothing is posted. These checks do not prove a tweet is true, so
look over what gets posted.

## Budget

The bot tweets daily until its estimated Claude and X spending for the month
reaches the budget, then stops until the next month (UTC). The budget is $10
unless you set the repository variable `TWEET_MONTHLY_BUDGET`, for example to
`5`. Draft runs and your own tweets count too. Spending is kept in
`spending.json` and shown in every run.

The budget is checked before each draft, and a draft already under way
finishes, so a month can end slightly above it. The figures are estimates from
list prices. For a hard limit, turn off auto-recharge in the Claude and X
consoles.

## One tweet a day

Only one live post is made per UTC day. If a run posts but fails to save
`history.json`, add that tweet by hand before running again.

## Tests

```bash
pip install -r daily_tweet/requirements.txt pytest
python -m pytest tests/test_daily_tweet.py
```

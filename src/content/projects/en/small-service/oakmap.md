---

title: "Oakmap: I Built a Mind Map for My Blog with Claude Code"

description: "Turning a blog into a map of its topics, from an npm package to a small web service"

pubDatetime: 2026-12-27

order: 2

translationKey: Oakmap

tags:

  - Oakmap
  - npm
  - script
  - blog
  - small-service
  - astro-blog
  - ClaudeCode
  - development
  
  
draft: false

---

Recently, in a job interview, I was asked if I had ever used an AI development tool such as Claude Code. I hadn’t. It made me wonder if I was falling behind on the latest tools. So I decided to give it a try.

I’ve also always wanted to build and run a small service of my own. I already had a feature in mind that I’d been wanting to build. So I decided to make it with Claude Code. Later, I’d like to add more features and grow it into a real service. Of course, it might never take off, but if it doesn’t, oh well.

The feature turns a blog into a graph of nodes and edges. In other words, it draws a mind map! I wanted to use it to make a map of my own thoughts, since it would show exactly what I’m interested in. I also wanted to put it on my blog as its main image expressing my blog’s identity in a single image.

So I installed Claude Code in VS Code, and set out to build the feature as an npm package that can be added to Astro blogs. I was going to use the Claude API to extract keywords. And just like that, I hacked together a first version.

But I worried that sending an entire blog with lots of posts to Claude would use a huge number of tokens just to read it. So, I decided to extract candidate keywords from the posts first and send Claude that list instead. I also sent the titles and subheadings for context. But it still missed some of the connections between topics. So, I decided to send the first paragraph of each post as well.

And since I can’t cover everyone else’s Claude API costs, I made it so users can add their own Claude API key to turn on LLM mode. First, it picks out candidate keywords, then the LLM refines them, and finally it draws the map based on the result. Without an API key, you can still use the package; it skips the LLM refinement step. You still get a map, though.

I built an npm package with this structure, added a map to my own Astro blog, and published the [package on npm](https://www.npmjs.com/package/astro-oakmap). Now, you can add it to your own Astro blog, too! Claude Code helped me with this part as well, and it was really easy and fast. So what am I going to do for a living?

Anyway! As it was, only developers with Astro blogs could use it. That wouldn’t do, since I also had ambitions to grow the service and make some money. So, with Claude Code, I made it possible to draw the map just by adding a `<script>` tag. Now, you can use it not only on Astro blogs but also on other types of sites.

Then I named it Oakmap: “oak” because my nickname is Acornjelly, plus “map”. I love the name. But I figured nobody would pay just to add a picture to their blog. So, I thought hard about what else this feature could be used for.

With this map, I can see the thoughts and interests expressed in my own blog. In other words, I can see my blog’s identity at a glance! So what if I compared it with someone else’s blog? What if I compared it with the average map of similar blogs? And what if I could see how it changes over time? It seemed like I could get more insights than I expected.

With that direction in mind, I used Claude Code to build a [free page](https://oakmap.app) that anyone can use just by visiting it, and I bought a domain. Then I deployed the site to a server on AWS. If you want, you can enter your blog’s address and see its map. I set a free quota so that people can try LLM mode for free.

![Oakmap home page with a box for a blog address and an example map](/image/oakmap/01_home_en.png)

I’ve even thought about how much I’d charge if it becomes a paid service someday. It still feels far off, but just imagining it makes me happy. If you’re interested in the paid version, I’ve set up a Google Form so you can get updates. If you’re looking forward to what’s next, leave your email on the [waitlist](https://forms.gle/y9g55VT54UAJwDtE6)!

For now, I just hope people start using it and add Oakmap to their own blogs soon. Even if it doesn’t make any money yet, that alone would be amazing and make me happy.

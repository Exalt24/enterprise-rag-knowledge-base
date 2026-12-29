import fs from 'fs';

const ARTICLE = 'api::article.article';

export default {
  register() {},

  // Runs on every start, so both steps check before they write.
  async bootstrap({ strapi }) {
    // The Next.js pages read published articles without a token.
    const role = await strapi.db
      .query('plugin::users-permissions.role')
      .findOne({ where: { type: 'public' } });

    for (const action of ['find', 'findOne']) {
      const where = { action: `${ARTICLE}.${action}`, role: role.id };
      const permissions = strapi.db.query('plugin::users-permissions.permission');
      if (!(await permissions.findOne({ where }))) {
        await permissions.create({ data: where });
      }
    }

    // A token for the WordPress import that can read, create and update articles and nothing else.
    // Strapi shows the key once, so it is written to a file the first time.
    const file = process.env.IMPORT_TOKEN_FILE;
    if (file && !fs.existsSync(file)) {
      const token = await strapi.service('admin::api-token').create({
        name: `wordpress-import-${Date.now()}`,
        description: 'WordPress import',
        type: 'custom',
        lifespan: null,
        permissions: [`${ARTICLE}.find`, `${ARTICLE}.create`, `${ARTICLE}.update`],
      });
      fs.writeFileSync(file, token.accessKey, { mode: 0o600 });
    }
  },
};

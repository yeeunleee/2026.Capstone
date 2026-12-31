from setuptools import setup
from glob import glob
setup(name='navigation_grasp_skill', version='0.1.0', packages=['navigation_grasp_skill'],
      data_files=[('share/ament_index/resource_index/packages',['resource/navigation_grasp_skill']),
                  ('share/navigation_grasp_skill',['package.xml']),
                  ('share/navigation_grasp_skill/launch',glob('launch/*.launch.py'))],
      install_requires=['setuptools'], zip_safe=False,
      maintainer='Navigation team',maintainer_email='navigation@example.invalid',
      description='Reusable grasp action adapter',license='Proprietary',
      entry_points={'console_scripts':['grasp_server = navigation_grasp_skill.server:main',
                                       'grasp_client = navigation_grasp_skill.client:main']})

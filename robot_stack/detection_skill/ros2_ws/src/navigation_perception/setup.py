from setuptools import setup
setup(name='navigation_perception', version='0.1.0', packages=['navigation_perception'],
      data_files=[('share/ament_index/resource_index/packages', ['resource/navigation_perception']),
                  ('share/navigation_perception', ['package.xml'])],
      entry_points={'console_scripts': [
          'input_gate = navigation_perception.input_gate:main',
          'detector = navigation_perception.detector:main',
          'strict_depth = navigation_perception.strict_depth:main',
          'strict_tracking = navigation_perception.strict_tracking:main',
          'standard_adapter = navigation_perception.standard_adapter:main']})
